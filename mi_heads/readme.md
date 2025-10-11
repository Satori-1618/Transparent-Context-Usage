# MI Head Generation

This module discovers **per‑row attention heads**  used by the
**MI‑based explanation** method (`--method mi`) in `explanation_generation/run_explanations.py`.

- We keep the original implementation by **@mainuliitkgp** under `mi_heads/legacy/`
  (see `CONTRIBUTORS.md`).  
- This adapter (`generate_heads.py`) feeds your prepared behavior‑split CSVs to the
  legacy pipeline and writes **`mi_score_*.csv`** next to each source CSV.

## Outputs

For each instance CSV in `data/<dataset>_results_<model>[_<base>]` we create:

mi_score_<source>.csv


with exactly **one** of these columns (per row, aligned to the source CSV):

- `Context Head`  (for non‑memory instances)
- `Memory Head`   (for memory instances)

These are consumed automatically by `run_explanations.py --method mi`.

## Usage

```bash
# Generate MI heads for a dataset/model (uses legacy code via import or subprocess)
python -m mi_heads.generate_heads \
  --model EleutherAI/pythia-6.9b \
  --dataset double_conflicting \
  --data-root ./data \
  --device cuda \
  --topk 10 --batch-size 2
