# Agent Instructions (`waiter-cookbook`)

This repository contains client-side tutorials, reusable recipes, and agent skills built on top of the Waiter Core API (`weightlabs-waiter` and `waiter-mcp`).

## Core Conventions

1. **Always branch and fork safely:** Never mutate a base model in place. Open a copy-on-write branch (`create_branch`), fork before speculative edits (`fork`), and check `eval_drift()` after every committed change. Roll back with `revert()` when collateral KL drift spikes.
2. **Compose from Core primitives:** Recipes should build cleanly on atomic primitives (`tensor_svd`, `layer_gram`, `project_vocab`, `trace`, `causal_scan`, `intervene`, `grad_probe`, `apply_patches`, `import_lora`, `exec_python`, `diff`, `eval_drift`, `sample`, `logprobs`, and `export_safetensors`) rather than hiding behavior inside opaque abstractions.
3. **Keep recipes runnable and tested:** Every script in `tutorials/` and `waiter_cookbook/recipes/` must expose a pure function accepting an optional `client` parameter so `pytest` can run it end-to-end against `httpx.MockTransport` without requiring a live GPU.
4. **MCP default profile:** Use `waiter-mcp` (default `--profile core`, 23 tools and 3 prompts) for agent workflows. Only pass `--profile full` when a task explicitly requires legacy or extended endpoints.
5. **Clean public scope:** This repo is strictly client-side and Apache-2.0 licensed. Never check in API keys, credentials, `.safetensors` artifacts, or private backend details.
