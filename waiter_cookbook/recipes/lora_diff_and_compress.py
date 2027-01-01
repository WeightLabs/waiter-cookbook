"""Recipe: LoRA Diff, Low-Rank Compression, & Delta Export.

Import an adapter onto a branch, measure its singular value spectrum with
``diff()``, compress every modified weight delta to rank ``k`` inside the
zero-copy GPU sandbox on a fork, compare KL drift and logprobs, and export a
compact ``.safetensors`` artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from waiter_cookbook.helpers import commit_with_drift_guard, extract_kl_div, get_client

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _build_compress_code(rank: int) -> str:
    return f"""
import torch

target_rank = {int(rank)}
stats = []
for name in list(weights.modified_params()):
    delta = weights.delta(name).float()
    if delta.ndim != 2 or min(delta.shape) <= target_rank:
        continue
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    k = min(target_rank, s.shape[0])
    approx = (u[:, :k] * s[:k]) @ vh[:k, :]
    retained = float((s[:k].pow(2).sum()) / (s.pow(2).sum() + 1e-12))
    base_tensor = weights[name] - delta.to(weights[name].dtype)
    weights[name] = base_tensor + approx.to(weights[name].dtype)
    stats.append({{"param": name, "rank": k, "retained_energy": round(retained, 4)}})

RESULT = {{"compressed_tensors": len(stats), "stats": stats}}
""".strip()


def run_lora_diff_and_compress(
    *,
    model_id: str = DEFAULT_MODEL,
    lora_repo: str,
    rank: int = 4,
    eval_items: list[dict[str, Any]] | None = None,
    max_kl: float = 0.08,
    export_path: str | Path | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Import a LoRA adapter, compress its weight delta to rank ``rank``, and verify drift."""
    waiter = get_client(client)
    items = eval_items or [
        {"prompt": "The capital of France is", "completion": " Paris"},
        {"prompt": "Solve: 17 * 23 =", "completion": " 391"},
    ]

    full_branch = waiter.create_branch(model_id, name="lora-original")
    full_branch.import_lora(lora_repo, message=f"import {lora_repo}")

    diff_summary = full_branch.diff(top_k_sv=8)
    full_drift = full_branch.eval_drift()

    compressed_fork = full_branch.fork(name=f"lora-rank-{rank}")
    guard = commit_with_drift_guard(
        compressed_fork,
        lambda br: br.exec_python(
            _build_compress_code(rank),
            auto_commit=True,
            commit_message=f"compress_rank_{rank}",
        ),
        max_kl=max_kl,
    )

    score_check = compressed_fork.logprobs(items, compare_base=True)
    exported_bytes = 0
    if guard.accepted and export_path is not None:
        blob = compressed_fork.export_safetensors(export_path, fmt="delta")
        exported_bytes = len(blob)

    return {
        "model_id": model_id,
        "lora_repo": lora_repo,
        "target_rank": rank,
        "original_branch_id": full_branch.branch_id,
        "compressed_branch_id": compressed_fork.branch_id,
        "diff_summary": diff_summary,
        "kl_original": extract_kl_div(full_drift),
        "kl_compressed": guard.kl_div,
        "accepted": guard.accepted,
        "logprob_comparison": score_check,
        "exported_bytes": exported_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diff and low-rank compress a LoRA weight delta.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hosted base model ID")
    parser.add_argument("--lora", required=True, help="Hugging Face LoRA adapter repo ID")
    parser.add_argument("--rank", type=int, default=4, help="Target rank k for SVD truncation")
    parser.add_argument("--max-kl", type=float, default=0.08, help="Maximum allowed KL divergence")
    parser.add_argument("--export", default=None, help="Optional output path for compressed .safetensors delta")
    args = parser.parse_args()

    report = run_lora_diff_and_compress(
        model_id=args.model,
        lora_repo=args.lora,
        rank=args.rank,
        max_kl=args.max_kl,
        export_path=args.export,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
