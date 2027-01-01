"""End-to-end offline tests verifying all four progressive tutorials execute cleanly."""

from __future__ import annotations

import importlib.util
from pathlib import Path

TUTORIALS_DIR = Path(__file__).resolve().parent.parent / "tutorials"


def _load_tutorial(filename: str):
    path = TUTORIALS_DIR / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tutorial_101_hello_waiter(mock_waiter, tmp_path: Path):
    client, _ = mock_waiter
    mod = _load_tutorial("101_hello_waiter.py")
    out = tmp_path / "hello.safetensors"
    result = mod.run(client=client, export_path=out)
    assert result["exported_bytes"] > 0
    assert out.is_file()
    assert len(result["top_singular_values"]) > 0


def test_tutorial_201_inspect_and_localize(mock_waiter):
    client, _ = mock_waiter
    mod = _load_tutorial("201_inspect_and_localize.py")
    result = mod.run(client=client)
    assert result["trace_layers"] == 3
    assert len(result["top_causal_sites"]) == 3
    assert result["vocab_xray"]["tokens"]


def test_tutorial_301_post_training_autopsy(mock_waiter):
    client, _ = mock_waiter
    mod = _load_tutorial("301_post_training_autopsy.py")
    result = mod.run(client=client)
    assert result["undo_accepted"] is True
    assert result["num_diff_params"] == 1


def test_tutorial_401_grad_probe_and_sandbox(mock_waiter):
    client, _ = mock_waiter
    mod = _load_tutorial("401_grad_probe_and_sandbox.py")
    result = mod.run(scales=[0.005, 0.01], client=client)
    assert result["grad_probe_params"] == 1
    assert len(result["leaderboard"]) == 2
    assert all("kl_div" in row for row in result["leaderboard"])
