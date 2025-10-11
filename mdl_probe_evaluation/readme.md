# MDL‑Probe (Prequential Coding) Evaluation

This module reports  how well a simple online
classifier can predict the **side label** (A vs B JSON) from **Top‑K explanation
features**. Lower bits per example ⇒ **more predictable** / **more simulatable**.

- Works with explanations produced by `explanation_generation/run_explanations.py`.
- Shares the same feature policy as MI: **Top‑K per segment**, always on **non‑other** tokens.
- Dual‑context datasets concatenate features from both segments.

> Legacy implementation credit for the MDL methodology and original scripts:
> **Sagnik Ray Choudhury (@sagnik)**.  
> This module is an integration wrapper with unified I/O and CLIs.

---

## Inputs

- Two attribution JSONs resolved by `explanation_evaluation.core.resolve(...)`
  for the chosen `{dataset, model, method}`.
- Feature vectors built from attribution scores/ranks (see **Feature construction**).

### Feature construction 

- **Single‑context** datasets (e.g., `conflicting`, `irrelevant`):
  Top‑K tokens from the single segment (e.g., `context` or `irrel_ctx`).
- **Dual‑context** datasets (`double_conflicting`, `mixed`, `double_conflicting_swap`, `irrelevant_swap`):
  Top‑K from **segment‑1** + Top‑K from **segment‑2** (concatenated).
- Selection by `--vector_mode`:
  - `score_only`  → scores only
  - `rank_only`   → global ranks only
  - `score_and_rank` → scores followed by ranks
- Order inside each Top‑K: `--order desc` (by score) or `--order prompt` (by original position)
- Score source: `--score_source {auto|normalized|raw}`

### Labels

- A‑side JSON → label 0  
- B‑side JSON → label 1  
(Mapping is handled internally from the dataset’s naming convention.)

---

## Output

- **STDOUT**: one number, controlled by `--output`
  - `bits`: **avg bits per example** (prequential code length; lower is better)
  - `acc`: accuracy of the online classifier
  - `total_bits`: total bits over the coded stream
- **CSV (optional)**: `results/mdl_probe/<exp-id>/mdl_probe.csv`
  - `<exp-id> = <model>_<base-or-default>_<dataset>_<method>_k<TOPK>_<vector_mode>_<order>`
  - Columns include: `avg_bits_per_example`, `std_bits_per_example`, `avg_accuracy`,
    `std_accuracy`, `avg_total_bits`, `avg_coded_examples`, plus config metadata.

---

## Usage

```bash
python -m mdl_probe_evaluation.mdl_single \
  --dataset {conflicting|irrelevant|double_conflicting|double_conflicting_swap|mixed|irrelevant_swap} \
  --method  {abl|grad|attn|mi} \
  --model   <hf-model-id> \
  [--topk 10] \
  [--vector_mode {score_only|rank_only|score_and_rank}] \
  [--order {desc|prompt}] \
  [--score_source {auto|normalized|raw}] \
  [--drop_nan_records {off|segment|global}] \
  [--runs 10] [--warmup 512] [--clf {sgd|mlp}] \
  [--output {bits|acc|total_bits}] [--save_csv]
