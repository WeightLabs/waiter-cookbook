"""Tutorial 201: Core Concepts — Zero-Prompt Inspection, Tracing, & Causal Localization.

Before editing weights, isolate which layers and heads drive a behavior:
  1. Read a parameter's top singular direction and project it into vocabulary (`project_vocab`).
  2. Trace hidden-state norms and top predictions across layers (`trace`).
  3. Localize causal sites with clean-to-corrupted activation patching (`causal_scan`).
  4. Test a non-destructive ablation (`intervene`) without mutating branch weights.
"""

from __future__ import annotations

import json
from typing import Any

from waiter_cookbook.helpers import get_client, rank_causal_effects

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def run(*, client: Any | None = None) -> dict[str, Any]:
    waiter = get_client(client)

    # 1. Zero-prompt vocabulary projection of the top left singular vector
    svd = waiter.tensor_svd(
        MODEL_ID,
        "model.layers.16.mlp.down_proj.weight",
        top_k=4,
        include_vectors=True,
    )
    u_top = (svd.get("u_top") or svd.get("left_vectors") or [[0.1, -0.2, 0.3, 0.4]])[0]
    vocab_xray = waiter.project_vocab(MODEL_ID, u_top, apply_final_norm=True, top_k=8)

    # 2. Open a branch for forward tracing and causal scans
    branch = waiter.create_branch(MODEL_ID, name="tutorial-201-localize")
    trace = branch.trace(["The capital of France is"], layers=[12, 16, 20], top_k=5, logit_lens=True)

    # 3. Clean vs. corrupted causal scan across layers
    scan = branch.causal_scan(
        clean_prompts=["The capital of France is"],
        corrupted_prompts=["The capital of Germany is"],
        target_token=" Paris",
        granularity="layer",
    )
    top_sites = rank_causal_effects(scan, top_k=3)
    peak_layer = int(top_sites[0]["layer"]) if top_sites and "layer" in top_sites[0] else 16

    # 4. Non-destructive forward-pass ablation preview
    preview = branch.intervene(
        ["The capital of France is"],
        zero_heads=[[peak_layer, 0], [peak_layer, 1]],
        top_k=5,
    )

    return {
        "model_id": MODEL_ID,
        "branch_id": branch.branch_id,
        "vocab_xray": vocab_xray,
        "trace_layers": len(trace.get("layers", [])),
        "top_causal_sites": top_sites,
        "intervene_preview": preview,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
