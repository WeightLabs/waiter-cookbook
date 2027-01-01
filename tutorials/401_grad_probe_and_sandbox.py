"""Tutorial 401: Advanced — Gradient Probes, GPU Sandbox, & Parallel Branch Tournaments.

Combines single-pass gradient SVD probing with parallel copy-on-write forks and
batched scoring so you can sweep surgical edit strengths in a single pass:
  1. Compute top gradient singular directions on target weights (`grad_probe`).
  2. Fork one zero-copy branch per candidate scale (`fork`).
  3. Apply a custom GPU PyTorch update inside each fork (`exec_python`).
  4. Rank all candidate forks together (`batch_score`) and inspect KL drift (`eval_drift`).
"""

from __future__ import annotations

import json
from typing import Any

from waiter_cookbook.helpers import extract_kl_div, get_client

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
TARGET_PARAM = "model.layers.15.mlp.down_proj.weight"


def _step_code(param: str, alpha: float) -> str:
    return f"""
import torch

w = weights[{param!r}].float()
u, s, vh = torch.linalg.svd(w, full_matrices=False)
rank1 = (s[0] * torch.outer(u[:, 0], vh[0]))
weights[{param!r}] = (w + ({alpha!r}) * rank1).to(weights[{param!r}].dtype)
RESULT = {{"param": {param!r}, "alpha": {alpha!r}}}
""".strip()


def run(
    *,
    scales: list[float] | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    waiter = get_client(client)
    alphas = scales or [0.005, 0.01, 0.02]

    root = waiter.create_branch(MODEL_ID, name="tutorial-401-root")

    # 1. Single-pass gradient SVD probe on the target weight matrix
    probe = root.grad_probe(
        examples=[{"prompt": "Solve: 17 * 23 =", "target_token": " 391"}],
        target_params=[TARGET_PARAM],
        top_k_svd=4,
    )

    # 2. Fork one branch per candidate step size and run a custom GPU transform
    forks = []
    for alpha in alphas:
        fork = root.fork(name=f"alpha-{alpha}")
        fork.exec_python(_step_code(TARGET_PARAM, alpha), auto_commit=True, commit_message=f"step_{alpha}")
        forks.append((alpha, fork))

    # 3. Score every fork in one batched request
    score_items = [
        (fork, [{"prompt": "Solve: 17 * 23 =", "completion": " 391"}])
        for _, fork in forks
    ]
    batched = waiter.batch_score(score_items, use_prefix_cache=True)
    batch_results = batched.get("results", [])

    # 4. Pair target score with collateral KL drift
    leaderboard = []
    for idx, (alpha, fork) in enumerate(forks):
        drift = fork.eval_drift()
        score_entry = batch_results[idx] if idx < len(batch_results) else {}
        leaderboard.append(
            {
                "alpha": alpha,
                "branch_id": fork.branch_id,
                "kl_div": extract_kl_div(drift),
                "score": score_entry,
            }
        )

    return {
        "model_id": MODEL_ID,
        "root_branch_id": root.branch_id,
        "grad_probe_params": len(probe.get("params", probe.get("results", []))),
        "leaderboard": leaderboard,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
