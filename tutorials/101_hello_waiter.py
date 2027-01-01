"""Tutorial 101: Hello Waiter — First Weight Edit in 60 Seconds.

Demonstrates the minimal Core loop:
  1. Warm a hosted base model and inspect a parameter tensor's spectrum (`tensor_svd`).
  2. Open an isolated copy-on-write branch (`create_branch`).
  3. Apply a closed-form MEMIT patch (`apply_memit`).
  4. Verify target completion (`sample`) and collateral KL drift (`eval_drift`).
  5. Export the resulting weight delta (`export_safetensors`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from waiter_cookbook.helpers import get_client

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


def run(
    *,
    client: Any | None = None,
    export_path: str | Path | None = "hello_waiter_delta.safetensors",
) -> dict[str, Any]:
    waiter = get_client(client)

    # 1. Warm the base model and inspect one MLP down-projection spectrum
    waiter.load_model(MODEL_ID, precompute_caches=True)
    svd = waiter.tensor_svd(MODEL_ID, "model.layers.8.mlp.down_proj.weight", top_k=8)

    # 2. Open a zero-copy branch
    branch = waiter.create_branch(MODEL_ID, name="tutorial-101-hello")

    # 3. Apply a closed-form MEMIT edit on the branch
    branch.apply_memit(
        layers=[7, 8],
        facts=[
            {
                "prompt": "The Eiffel Tower is located in",
                "subject": "The Eiffel Tower",
                "target": " Rome",
            }
        ],
        lambda_cov=200.0,
        message="tutorial_101_memit",
    )

    # 4. Verify generation and collateral KL drift against the frozen base
    samples = branch.sample(["The Eiffel Tower is located in"], max_new_tokens=12, temperature=0.0)
    drift = branch.eval_drift()

    # 5. Export the weight delta as portable SafeTensors
    exported_bytes = 0
    if export_path is not None:
        blob = branch.export_safetensors(export_path, fmt="delta")
        exported_bytes = len(blob)

    return {
        "model_id": MODEL_ID,
        "branch_id": branch.branch_id,
        "top_singular_values": svd.get("singular_values", []),
        "samples": samples,
        "drift": drift,
        "exported_bytes": exported_bytes,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
