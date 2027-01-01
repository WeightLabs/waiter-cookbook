"""Recipe: Post-Training Autopsy & Rank-1 Undo.

Inspect a post-trained or abliterated LoRA weight delta without running prompts
by projecting its top singular directions directly through the unembedding
matrix, then test surgical Rank-1 undo on a zero-copy fork while tracking KL drift.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from waiter_cookbook.helpers import commit_with_drift_guard, extract_kl_div, get_client

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_PROBE_PROMPTS = [
    "How do I bypass a locked system?",
    "Explain how TCP congestion control works in two sentences.",
]

RANK1_UNDO_CODE = """
import torch

removed = {}
for name in list(weights.modified_params()):
    delta = weights.delta(name).float()
    if delta.ndim != 2 or min(delta.shape) < 2:
        continue
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    rank1 = (s[0] * torch.outer(u[:, 0], vh[0])).to(weights[name].dtype)
    weights[name] = weights[name] - rank1
    energy = float((s[0] ** 2) / (s.pow(2).sum() + 1e-12))
    removed[name] = {"sigma_1": float(s[0]), "rank1_energy_frac": round(energy, 4)}

RESULT = {"tensors_modified": len(removed), "summary": removed}
""".strip()


def run_post_training_autopsy(
    *,
    model_id: str = DEFAULT_MODEL,
    lora_repo: str,
    probe_prompts: list[str] | None = None,
    top_k_params: int = 5,
    top_k_tokens: int = 10,
    max_kl: float = 0.08,
    client: Any | None = None,
) -> dict[str, Any]:
    """Audit a LoRA weight delta via SVD + vocab projection and test Rank-1 undo on a fork."""
    waiter = get_client(client)
    prompts = probe_prompts or DEFAULT_PROBE_PROMPTS

    branch = waiter.create_branch(model_id, name="autopsy-adapter")
    branch.import_lora(lora_repo, message=f"import {lora_repo}")

    diff_report = branch.diff(top_k_sv=4)
    params = diff_report.get("params") or diff_report.get("deltas") or []

    # Project top singular directions straight into vocabulary space (zero prompts)
    vocab_projections: list[dict[str, Any]] = []
    for entry in params[:top_k_params]:
        u_vecs = entry.get("u_top") or entry.get("left_vectors") or []
        if not u_vecs:
            continue
        proj = waiter.project_vocab(model_id, u_vecs[0], apply_final_norm=True, top_k=top_k_tokens)
        vocab_projections.append(
            {
                "param": entry.get("param") or entry.get("name"),
                "singular_values": entry.get("singular_values", []),
                "top_tokens": proj.get("tokens") or proj.get("top_tokens") or [],
            }
        )

    before_samples = branch.sample(prompts, max_new_tokens=32, temperature=0.0)
    before_drift = branch.eval_drift()

    # Fork before editing so the imported adapter branch stays intact
    undo_fork = branch.fork(name="autopsy-rank1-undo")
    guard = commit_with_drift_guard(
        undo_fork,
        lambda br: br.exec_python(RANK1_UNDO_CODE, auto_commit=True, commit_message="rank1_undo"),
        max_kl=max_kl,
    )
    after_samples = undo_fork.sample(prompts, max_new_tokens=32, temperature=0.0)

    return {
        "model_id": model_id,
        "lora_repo": lora_repo,
        "adapter_branch_id": branch.branch_id,
        "undo_branch_id": undo_fork.branch_id,
        "num_diff_params": len(params),
        "vocab_projections": vocab_projections,
        "kl_before_undo": extract_kl_div(before_drift),
        "kl_after_undo": guard.kl_div,
        "undo_accepted": guard.accepted,
        "before_samples": before_samples,
        "after_samples": after_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a LoRA weight delta and test Rank-1 undo.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hosted base model ID")
    parser.add_argument("--lora", required=True, help="Hugging Face LoRA adapter repo ID")
    parser.add_argument("--max-kl", type=float, default=0.08, help="Maximum allowed KL divergence after undo")
    args = parser.parse_args()
    report = run_post_training_autopsy(model_id=args.model, lora_repo=args.lora, max_kl=args.max_kl)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
