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


with one of these head columns (per row, aligned to the source CSV):

- `Context Head`  (for non‑memory instances)
- `Memory Head`   (for memory instances)

These are consumed automatically by `run_explanations.py --method mi`.
The adapter also records the head-selection schema/objective, requested and
effective model/tokenizer revisions, explicit target orientation, resolved
layer search, tokenization policy, selector-input and per-row prompt hashes,
source indices, and both first candidate-token ids. These fields are verified
rather than relabelled and are required before a causal case can be approved.

## Usage

```bash
# Generate MI heads for a dataset/model (uses legacy code via import or subprocess)
python -m mi_heads.generate_heads \
  --model EleutherAI/pythia-6.9b \
  --revision <40-character-model-commit> \
  --tokenizer-revision <40-character-tokenizer-commit> \
  --dataset double_conflicting \
  --base-dataset conflictqa \
  --data-root ./data \
  --device cuda \
  --max-rows 200
```

`--device mps` is supported in float32. Set
`PYTORCH_ENABLE_MPS_FALLBACK=1` for the Qwen pilot. Install
`requirements-mi.txt` for the TransformerLens path.
