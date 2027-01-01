"""Shared helpers for branching safely, guarding KL drift, and summarizing Waiter results."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator


def get_client(client: Any | None = None) -> Any:
    """Return an existing client or instantiate ``WaiterClient`` from environment credentials."""
    if client is not None:
        return client
    try:
        from waiter import WaiterClient
    except ImportError as exc:
        raise RuntimeError(
            "weightlabs-waiter is required to connect to a live Waiter server. "
            "Install it with `pip install weightlabs-waiter` and run `waiter login` "
            "or set WAITER_API_KEY."
        ) from exc
    return WaiterClient()


@contextmanager
def safe_branch(
    client: Any,
    model_id: str,
    *,
    name: str | None = None,
    cleanup: bool = False,
) -> Iterator[Any]:
    """Open a copy-on-write branch and optionally delete it on exit."""
    branch = client.create_branch(model_id, name=name)
    try:
        yield branch
    finally:
        if cleanup:
            branch.delete()


@dataclass
class DriftCheckResult:
    """Result of applying an edit under a KL-divergence budget."""

    accepted: bool
    kl_div: float
    max_kl: float
    reverted: bool
    edit_result: Any
    drift_report: dict[str, Any]


def extract_kl_div(drift_report: dict[str, Any]) -> float:
    """Read KL divergence cleanly from a Waiter ``eval_drift`` response."""
    for key in ("kl_div", "mean_kl", "kl"):
        if key in drift_report and drift_report[key] is not None:
            return float(drift_report[key])
    return 0.0


def commit_with_drift_guard(
    branch: Any,
    edit_fn: Callable[[Any], Any],
    *,
    max_kl: float = 0.05,
    eval_prompts: list[str] | None = None,
) -> DriftCheckResult:
    """Apply ``edit_fn(branch)``, measure KL drift, and revert automatically if drift exceeds ``max_kl``."""
    edit_result = edit_fn(branch)
    drift_report = branch.eval_drift(prompts=eval_prompts)
    kl_div = extract_kl_div(drift_report)
    if kl_div > max_kl:
        branch.revert()
        return DriftCheckResult(
            accepted=False,
            kl_div=kl_div,
            max_kl=max_kl,
            reverted=True,
            edit_result=edit_result,
            drift_report=drift_report,
        )
    return DriftCheckResult(
        accepted=True,
        kl_div=kl_div,
        max_kl=max_kl,
        reverted=False,
        edit_result=edit_result,
        drift_report=drift_report,
    )


def rank_causal_effects(scan_result: dict[str, Any], *, top_k: int = 5) -> list[dict[str, Any]]:
    """Return top causal sites sorted descending by absolute indirect effect."""
    raw = scan_result.get("effects") or scan_result.get("results") or scan_result.get("scores") or []
    scored: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        effect = item.get("effect", item.get("indirect_effect", item.get("score", 0.0)))
        entry = dict(item)
        entry["effect"] = float(effect)
        scored.append(entry)
    scored.sort(key=lambda row: abs(row["effect"]), reverse=True)
    return scored[:top_k]
