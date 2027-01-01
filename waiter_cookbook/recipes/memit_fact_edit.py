"""Recipe: Multi-Layer MEMIT Fact Edit with KL Guardrail.

Warm cached input covariance, inspect the layer Gram eigenspectrum, compile a
closed-form MEMIT update across target MLP layers on a copy-on-write branch,
verify collateral KL drift with automatic rollback, and optionally export the
resulting SafeTensors weight delta.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from waiter_cookbook.helpers import commit_with_drift_guard, get_client

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_FACTS = [
    {"prompt": "The Eiffel Tower is located in", "subject": "The Eiffel Tower", "target": " Rome"}
]


def run_memit_fact_edit(
    *,
    model_id: str = DEFAULT_MODEL,
    facts: list[dict[str, Any]] | None = None,
    layers: list[int] | None = None,
    lambda_cov: float = 200.0,
    max_kl: float = 0.05,
    export_path: str | Path | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Compile a closed-form MEMIT edit under a KL-drift guard."""
    waiter = get_client(client)
    edit_facts = facts or DEFAULT_FACTS
    target_layers = layers or [6, 7, 8]

    # 1. Warm the base model and cached layer covariance
    waiter.load_model(model_id, precompute_caches=True)
    gram_info = waiter.layer_gram(model_id, target_layers[0], kind="mlp_in", top_k_eigs=8)

    # 2. Open a branch and record pre-edit generations
    branch = waiter.create_branch(model_id, name="memit-fact-edit")
    prompts = [f["prompt"] for f in edit_facts]
    before = branch.sample(prompts, max_new_tokens=16, temperature=0.0)

    # 3. Apply closed-form MEMIT under a KL-drift guard (auto-reverts if drift > max_kl)
    guard = commit_with_drift_guard(
        branch,
        lambda br: br.apply_memit(
            layers=target_layers,
            facts=edit_facts,
            lambda_cov=lambda_cov,
            message="cookbook_memit_edit",
        ),
        max_kl=max_kl,
    )

    after = branch.sample(prompts, max_new_tokens=16, temperature=0.0)
    exported_bytes = 0
    if guard.accepted and export_path is not None:
        blob = branch.export_safetensors(export_path, fmt="delta")
        exported_bytes = len(blob)

    return {
        "model_id": model_id,
        "branch_id": branch.branch_id,
        "layers": target_layers,
        "gram_top_eigs": gram_info.get("eigenvalues", gram_info.get("top_eigs", [])),
        "accepted": guard.accepted,
        "reverted": guard.reverted,
        "kl_div": guard.kl_div,
        "before_samples": before,
        "after_samples": after,
        "exported_bytes": exported_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile a closed-form MEMIT edit with KL guard.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hosted base model ID")
    parser.add_argument("--prompt", default=DEFAULT_FACTS[0]["prompt"], help="Fact prompt prefix")
    parser.add_argument("--subject", default=DEFAULT_FACTS[0]["subject"], help="Subject span inside prompt")
    parser.add_argument("--target", default=DEFAULT_FACTS[0]["target"], help="Target completion token(s)")
    parser.add_argument("--layers", nargs="+", type=int, default=[6, 7, 8], help="MLP layers to edit")
    parser.add_argument("--max-kl", type=float, default=0.05, help="Maximum allowed KL divergence")
    parser.add_argument("--export", default=None, help="Optional output path for .safetensors delta")
    args = parser.parse_args()

    report = run_memit_fact_edit(
        model_id=args.model,
        facts=[{"prompt": args.prompt, "subject": args.subject, "target": args.target}],
        layers=args.layers,
        max_kl=args.max_kl,
        export_path=args.export,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
