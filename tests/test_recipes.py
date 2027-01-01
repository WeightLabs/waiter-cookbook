"""End-to-end offline tests for all Waiter Cookbook recipes and drift guardrails."""

from __future__ import annotations

from pathlib import Path

from waiter_cookbook import (
    commit_with_drift_guard,
    run_double_dissociation,
    run_lora_diff_and_compress,
    run_memit_fact_edit,
    run_post_training_autopsy,
    safe_branch,
)


def test_post_training_autopsy_recipe(mock_waiter):
    client, state = mock_waiter
    report = run_post_training_autopsy(
        lora_repo="org/demo-abliterated-lora",
        client=client,
    )
    assert report["num_diff_params"] == 1
    assert len(report["vocab_projections"]) == 1
    assert report["undo_accepted"] is True
    assert report["adapter_branch_id"] != report["undo_branch_id"]
    assert any(path.endswith("/import_lora") for _, path in state.requests)
    assert any(path.endswith("/sandbox_exec") for _, path in state.requests)


def test_double_dissociation_recipe(mock_waiter):
    client, state = mock_waiter
    report = run_double_dissociation(client=client)
    assert report["ablation_accepted"] is True
    assert report["ablated_heads"] == [[16, 3], [16, 7]]
    assert report["probe_branch_id"] != report["ablation_branch_id"]
    assert any(path.endswith("/causal_scan") for _, path in state.requests)
    assert any(path.endswith("/intervene") for _, path in state.requests)
    assert any(path.endswith("/patches") for _, path in state.requests)


def test_memit_fact_edit_recipe_and_export(mock_waiter, tmp_path: Path):
    client, _ = mock_waiter
    out = tmp_path / "memit_delta.safetensors"
    report = run_memit_fact_edit(export_path=out, client=client)
    assert report["accepted"] is True
    assert report["reverted"] is False
    assert report["exported_bytes"] > 0
    assert out.read_bytes() == b"MOCK_SAFETENSORS_DELTA_BYTES"


def test_memit_drift_guard_auto_reverts_when_kl_too_high(mock_waiter, tmp_path: Path):
    client, state = mock_waiter
    state.kl_override = 0.25
    out = tmp_path / "should_not_exist.safetensors"
    report = run_memit_fact_edit(max_kl=0.05, export_path=out, client=client)
    assert report["accepted"] is False
    assert report["reverted"] is True
    assert report["exported_bytes"] == 0
    assert not out.exists()
    assert report["branch_id"] in state.reverted_branches


def test_lora_diff_and_compress_recipe(mock_waiter, tmp_path: Path):
    client, _ = mock_waiter
    out = tmp_path / "compressed.safetensors"
    report = run_lora_diff_and_compress(
        lora_repo="org/demo-lora",
        rank=4,
        export_path=out,
        client=client,
    )
    assert report["accepted"] is True
    assert report["target_rank"] == 4
    assert report["original_branch_id"] != report["compressed_branch_id"]
    assert out.is_file()


def test_safe_branch_cleanup_and_drift_guard_helper(mock_waiter):
    client, state = mock_waiter
    with safe_branch(client, "HuggingFaceTB/SmolLM2-135M", name="ephemeral", cleanup=True) as br:
        bid = br.branch_id
        assert bid in state.branches
        res = commit_with_drift_guard(br, lambda b: b.patch_heads(4, [0]), max_kl=0.05)
        assert res.accepted is True
    assert bid not in state.branches
