"""Repository hygiene, plugin manifest, and public-scope guardrails."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BANNED_PUBLIC_TERMS = [
    "tinker",
    "goodfire",
    "waiter_graph",
    "fisher_",
    "wiener",
    "blind backdoor firewall",
]


def test_claude_plugin_manifest_is_valid():
    manifest_path = REPO_ROOT / ".claude-plugin" / "plugin.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["name"] == "waiter-cookbook"
    assert data["mcpServers"]["waiter"]["command"] == "waiter-mcp"
    assert "--profile" in data["mcpServers"]["waiter"]["args"]
    assert "core" in data["mcpServers"]["waiter"]["args"]
    for skill_rel in data["skills"]:
        skill_md = (REPO_ROOT / skill_rel / "SKILL.md").resolve()
        assert skill_md.is_file(), f"Missing SKILL.md for plugin skill entry: {skill_rel}"


def test_no_internal_or_competitor_terms_in_public_repo():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".venv", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.name == "test_repo_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in BANNED_PUBLIC_TERMS:
            assert term not in text, f"Banned term {term!r} found in {path.relative_to(REPO_ROOT)}"
