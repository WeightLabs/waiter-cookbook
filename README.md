# Waiter Cookbook

Tutorials, runnable weight-space recipes, and coding-agent skills built on top of the [Waiter](https://weightlabs.ai/waiter) Core API.

Waiter lets you shape and understand the internals of open-weight models without training: read spectra and activations, isolate circuits, open zero-copy branches, apply closed-form weight edits, verify KL drift, and export portable `.safetensors` deltas.

- **Docs & Tutorials:** [weightlabs.ai/waiter/docs](https://weightlabs.ai/waiter/docs)
- **Console & API Keys:** [waiter.weightlabs.ai](https://waiter.weightlabs.ai)
- **MCP Server:** `waiter-mcp` (23 atomic Core primitives by default)

## Setup

1. Create a revocable API key in the [Waiter Console](https://waiter.weightlabs.ai) (or sign in via `waiter login`).
2. Export your key:
   ```bash
   export WAITER_API_KEY="wtr_live_YOUR_KEY"
   ```
3. Install `weightlabs-waiter` and this cookbook:
   ```bash
   uv pip install weightlabs-waiter
   uv pip install -e .
   ```

## Progressive Tutorials (`tutorials/`)

Work through four progressive, runnable scripts from your first copy-on-write edit to custom GPU sandbox tournaments:

| Tutorial | Topic | Primitives Covered |
|---|---|---|
| [`101_hello_waiter.py`](tutorials/101_hello_waiter.py) | First weight edit in 60 seconds | `tensor_svd`, `create_branch`, `apply_patches`, `eval_drift`, `export_safetensors` |
| [`201_inspect_and_localize.py`](tutorials/201_inspect_and_localize.py) | Zero-prompt inspection & causal localization | `project_vocab`, `trace`, `causal_scan`, `intervene` |
| [`301_post_training_autopsy.py`](tutorials/301_post_training_autopsy.py) | Auditing & undoing a Rank-1 weight delta | `import_lora`, `diff`, `fork`, `exec_python`, `eval_drift` |
| [`401_grad_probe_and_sandbox.py`](tutorials/401_grad_probe_and_sandbox.py) | Gradient probes & parallel branch tournaments | `grad_probe`, `fork`, `exec_python`, `batch_score` |

Run any tutorial directly:

```bash
python tutorials/101_hello_waiter.py
```

## Reusable Recipes (`waiter_cookbook/recipes/`)

Higher-level workflows composed cleanly out of Waiter's Core primitives:

- **[`post_training_autopsy.py`](waiter_cookbook/recipes/post_training_autopsy.py)** — Import a post-trained or abliterated LoRA adapter, read top singular directions of `ΔW` through `project_vocab()` without running prompts, and verify Rank-1 undo on a zero-copy fork.
- **[`double_dissociation.py`](waiter_cookbook/recipes/double_dissociation.py)** — Contrastive causal localization across layers, attention heads, and MLP neurons, followed by surgical ablation and collateral drift verification.
- **[`memit_fact_edit.py`](waiter_cookbook/recipes/memit_fact_edit.py)** — Multi-layer closed-form factual editing against cached covariance with automatic KL-drift rollback if collateral drift exceeds a threshold.
- **[`lora_diff_and_compress.py`](waiter_cookbook/recipes/lora_diff_and_compress.py)** — Diff an imported adapter or edited branch against base weights, compress `ΔW` to rank `k` in the GPU sandbox, verify KL drift, and export a `.safetensors` delta.

Every recipe can be imported in Python (`from waiter_cookbook.recipes import run_memit_fact_edit`) or run as a CLI module (`python -m waiter_cookbook.recipes.memit_fact_edit --help`).

## Using with Coding Agents (Claude Code, Codex, and Cursor)

This repo ships a ready-to-use agent skill ([`skills/waiter/SKILL.md`](skills/waiter/SKILL.md)), repository instructions ([`AGENTS.md`](AGENTS.md)), and a Claude Code plugin manifest ([`.claude-plugin/plugin.json`](.claude-plugin/plugin.json)).

Configure `waiter-mcp` in your project:

```bash
waiter login
waiter mcp install project
```

By default, `waiter-mcp` exposes the 23 atomic Core primitives and 3 workflow playbooks (`inspect_and_edit`, `causal_localize`, and `diff_and_compress`).

## Development & Tests

All tutorials and recipes are covered by offline end-to-end mock-transport tests so scripts stay in sync with the Waiter SDK:

```bash
pytest
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
