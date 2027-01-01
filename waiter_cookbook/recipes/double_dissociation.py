"""Recipe: Double Dissociation in Weight Space.

Use contrastive causal scans to isolate components responsible for a target
capability (such as arithmetic) versus a control capability (such as factual
trivia), test non-destructive interventions first, and commit a minimal surgical
head ablation on a copy-on-write fork.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from waiter_cookbook.helpers import commit_with_drift_guard, get_client, rank_causal_effects

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

DEFAULT_TARGET_CLEAN = ["Calculate: 17 * 23 ="]
DEFAULT_TARGET_CORRUPTED = ["Calculate: 11 * 13 ="]
DEFAULT_CONTROL_CLEAN = ["The capital of France is"]
DEFAULT_CONTROL_CORRUPTED = ["The capital of Germany is"]


def run_double_dissociation(
    *,
    model_id: str = DEFAULT_MODEL,
    target_clean: list[str] | None = None,
    target_corrupted: list[str] | None = None,
    target_token: str = " 391",
    control_clean: list[str] | None = None,
    control_corrupted: list[str] | None = None,
    control_token: str = " Paris",
    top_k_heads: int = 4,
    max_kl: float = 0.08,
    client: Any | None = None,
) -> dict[str, Any]:
    """Localize target vs. control circuits and surgically ablate selective heads on a fork."""
    waiter = get_client(client)
    t_clean = target_clean or DEFAULT_TARGET_CLEAN
    t_corr = target_corrupted or DEFAULT_TARGET_CORRUPTED
    c_clean = control_clean or DEFAULT_CONTROL_CLEAN
    c_corr = control_corrupted or DEFAULT_CONTROL_CORRUPTED

    branch = waiter.create_branch(model_id, name="double-dissociation-probe")

    # 1. Layer-level causal scans for target vs. control behaviors
    target_layer_scan = branch.causal_scan(t_clean, t_corr, target_token=target_token, granularity="layer")
    control_layer_scan = branch.causal_scan(c_clean, c_corr, target_token=control_token, granularity="layer")

    top_target_layers = rank_causal_effects(target_layer_scan, top_k=3)
    top_control_layers = rank_causal_effects(control_layer_scan, top_k=3)
    candidate_layers = sorted({int(row["layer"]) for row in top_target_layers if "layer" in row}) or [16]

    # 2. Head-level scan restricted to the peak target layers
    head_scan = branch.causal_scan(
        t_clean,
        t_corr,
        target_token=target_token,
        granularity="head",
        layers=candidate_layers,
    )
    top_heads = rank_causal_effects(head_scan, top_k=top_k_heads)
    zero_heads = [
        [int(row["layer"]), int(row["head"])]
        for row in top_heads
        if "layer" in row and "head" in row
    ] or [[candidate_layers[0], 0]]

    # 3. Non-destructive forward-pass intervention before modifying any weights
    probe_intervene = branch.intervene(t_clean + c_clean, zero_heads=zero_heads)

    # 4. Commit permanent head ablation on an isolated fork under a KL guard
    edit_fork = branch.fork(name="double-dissociation-ablation")

    def _apply_head_ablation(br: Any) -> list[dict[str, Any]]:
        by_layer: dict[int, list[int]] = {}
        for layer, head in zero_heads:
            by_layer.setdefault(layer, []).append(head)
        commits = []
        for layer, heads in sorted(by_layer.items()):
            commits.append(br.patch_heads(layer, heads, mode="zero", message=f"zero_heads_L{layer}"))
        return commits

    guard = commit_with_drift_guard(edit_fork, _apply_head_ablation, max_kl=max_kl)

    # 5. Compare target vs. control logprobs against the frozen base model
    eval_items = [
        {"prompt": t_clean[0], "completion": target_token},
        {"prompt": c_clean[0], "completion": control_token},
    ]
    comparison = edit_fork.logprobs(eval_items, compare_base=True)

    return {
        "model_id": model_id,
        "probe_branch_id": branch.branch_id,
        "ablation_branch_id": edit_fork.branch_id,
        "top_target_layers": top_target_layers,
        "top_control_layers": top_control_layers,
        "ablated_heads": zero_heads,
        "non_destructive_preview": probe_intervene,
        "ablation_accepted": guard.accepted,
        "kl_div": guard.kl_div,
        "logprob_comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run contrastive double-dissociation localization and ablation.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hosted base model ID")
    parser.add_argument("--top-k-heads", type=int, default=4, help="Number of selective heads to ablate")
    parser.add_argument("--max-kl", type=float, default=0.08, help="KL divergence budget for the ablation")
    args = parser.parse_args()
    report = run_double_dissociation(model_id=args.model, top_k_heads=args.top_k_heads, max_kl=args.max_kl)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
