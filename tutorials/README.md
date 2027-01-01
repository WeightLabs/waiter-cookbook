# Waiter Tutorials (100 → 400)

Four progressive, runnable Python scripts covering the Waiter Core API from your first copy-on-write edit to custom GPU sandbox tournaments.

1. **[`101_hello_waiter.py`](101_hello_waiter.py)** — Inspect a weight matrix (`tensor_svd`), open a copy-on-write branch (`create_branch`), apply a patch (`apply_patches`), measure KL drift (`eval_drift`), and export a `.safetensors` delta (`export_safetensors`).
2. **[`201_inspect_and_localize.py`](201_inspect_and_localize.py)** — Project singular directions into vocabulary space without prompts (`project_vocab`), trace activations (`trace`), run a clean-to-corrupted causal scan (`causal_scan`), and test a non-destructive ablation (`intervene`).
3. **[`301_post_training_autopsy.py`](301_post_training_autopsy.py)** — Import a LoRA adapter (`import_lora`), inspect `ΔW` spectra (`diff`), fork safely (`fork`), and undo the Rank-1 component in the GPU sandbox (`exec_python`).
4. **[`401_grad_probe_and_sandbox.py`](401_grad_probe_and_sandbox.py)** — Run a single-pass gradient SVD probe (`grad_probe`), fork parallel candidate branches (`fork`), apply custom GPU transforms (`exec_python`), and rank candidates in one batch (`batch_score`).

## Running a Tutorial

```bash
export WAITER_API_KEY="wtr_live_YOUR_KEY"
python tutorials/101_hello_waiter.py
```
