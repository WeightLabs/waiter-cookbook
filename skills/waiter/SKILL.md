---
name: waiter
description: Inspect, localize, branch, edit, verify, and export open-weight model checkpoints using Waiter Core primitives over waiter-mcp or the waiter CLI.
---

# Waiter Core Workflow

Waiter lets you shape and understand the internals of open-weight models without training. Prefer `waiter-mcp` (23 atomic Core primitives) when available, or use `waiter ... --json` in the shell.

## 1. Inspect Before Editing
- Inventory, import, or upload models and list tensors: `waiter_list_models`, `waiter_add_hf_model`, `waiter_upload_custom_model`, `waiter_list_tensors`
- Read weight spectra and cached covariance without prompts: `waiter_tensor_svd`, `waiter_layer_gram`, `waiter_project_vocab`
- Localize behaviors causally before modifying weights: `waiter_trace`, `waiter_causal_scan`, `waiter_intervene`, `waiter_grad_probe`

## 2. Branch and Fork Safely
- Open an isolated copy-on-write branch: `waiter_create_branch`
- Always fork before speculative edits or hypothesis sweeps: `waiter_fork_branch`
- Compare deltas against base or sibling branches: `waiter_diff_branches`
- Roll back immediately if drift spikes: `waiter_revert_branch`

## 3. Edit, Verify, and Export
- Apply structured patches, import LoRA adapters, or run zero-copy GPU Python transforms: `waiter_apply_patch`, `waiter_import_lora`, `waiter_exec_python`
- Verify target behavior and collateral KL drift after every edit: `waiter_sample`, `waiter_logprobs`, `waiter_eval_drift`
- Export verified deltas or PEFT LoRA adapters: `waiter_export_branch`

## Guardrails
- Check `waiter_eval_drift` after every committed weight change.
- Keep edits minimal (low-rank, head-level, or neuron-level) before widening layer scope.
- Never commit API keys or raw `.safetensors` artifacts into version control.
