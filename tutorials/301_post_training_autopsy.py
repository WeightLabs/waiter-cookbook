"""Tutorial 301: Cookbook Abstractions — Auditing & Undoing a Rank-1 Weight Delta.

Shows how higher-level workflows compose directly out of Waiter Core primitives
by delegating to ``run_post_training_autopsy`` on a sample LoRA adapter.
"""

from __future__ import annotations

import json
from typing import Any

from waiter_cookbook.recipes.post_training_autopsy import run_post_training_autopsy

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LORA = "WeightLabs/example-rank1-adapter"


def run(
    *,
    model_id: str = DEFAULT_MODEL,
    lora_repo: str = DEFAULT_LORA,
    client: Any | None = None,
) -> dict[str, Any]:
    return run_post_training_autopsy(
        model_id=model_id,
        lora_repo=lora_repo,
        max_kl=0.08,
        client=client,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
