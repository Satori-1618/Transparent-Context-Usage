# Causal validation of highlight explanations

This optional extension asks whether a highlighted prompt-token state has
answer-relevant causal leverage beyond a distance-matched, causally exposed,
non-highlighted control. In the executable protocol, "equally distant" is
implemented as the nearest eligible same-side control within a predeclared
two-token distance caliper. It targets the paper's RQ3 failures: the model follows
the context answer although no gold-answer token appears among the top-5
highlighted tokens.

The extension consumes the authors' artifacts; it does not replace their
highlight-utility metrics:

```text
behavior split -> MI head -> highlight explanation -> frozen cases
              -> blinded review -> layerwise activation patching
```

## Estimand

For receiver answer `A_R`, the donor context replaces every whole-word
occurrence of `A_R` with the competing answer `A_D`. Before patching, the
receiver must prefer `A_R` and the donor must prefer `A_D` on the first-token
margin

```text
m(x) = logit(A_D | x) - logit(A_R | x).
```

At each selected decoder layer, donor `resid_post` states are patched into the
receiver at:

- the gold answer span (positive anchor);
- the highlighted whole word (with its frozen semantic category);
- a token-width/lexical-class-matched, non-highlighted control with the same gold occurrence and
  causal exposure, selected by nearest distance within caliper 2.

A receiver-to-receiver patch at the highlight is the technical sham. The
primary layerwise contrast is `effect(highlight) - effect(control)`; the
case-level scalar is its signed normalized depth AUC. The final block is kept as
a structural null and excluded from that AUC.

## Why the confirmatory control uses caliper 2

An exact-distance rule is incompatible with the causal control here. For two
distinct equal-width sites tied to the same gold occurrence, exact distance
places them on opposite sides of the gold span. Because the donor edit occurs
inside that span, the two sites then have different numbers of prior donor
divergences. The pre-gold patch is a structural zero rather than a fair
control.

The confirmatory rule therefore holds causal exposure fixed and minimizes the
remaining distance difference:

```text
same gold occurrence
+ same prompt region, token width, lexical class and donor/receiver token ids
+ same positive prefix-divergence count
+ nearest eligible distance, with |distance gap| <= 2
```

The signed and absolute distance gaps are frozen in the case and written to
every patch-result row. Approval requires the declared caliper to be exactly
two. A gap-zero build is retained only as a structural diagnostic; it is not
the primary experiment.

The following numbers are local, unshipped preflight observations from
2026-07-14, not paper results. The corrected 142-row legacy ATTN audit must not
be treated as evidence: once
the same gold occurrence is enforced, its apparent exact matches disappear
(zero gap-zero cases). Caliper 2 yields 14 pending cases, including two
heuristic nearby-descriptor candidates. The fully pinned 20-row MI/MPS
preflight completed head selection and explanation
generation but yielded no RQ3 top-5 failures (19 rows failed the RQ3 gate and
one had donor/receiver token-length mismatch). A larger behavior slice is
therefore the next data-producing run.

As an implementation-only MPS smoke test, two of the pending legacy caliper
cases ran at layers 0, 18 and 35: 24 intervention rows, zero sham effect, zero
final-layer structural-null effect, and positive gold anchors in both cases.
The hardened runner correctly labelled this `EXPLORATORY`. Because their
explanations are legacy ATTN records, this validates execution only and is not
confirmatory evidence. A fresh pinned one-row MI rerun also completed on MPS,
selected `L32H6` over all 36 layers, emitted schema-3 provenance, and correctly
excluded the row because it was not an RQ3 top-5 failure.

## Reproducible MPS pilot

The commands below pin the Qwen and dataset snapshots that were present during
that local preflight. Keep the same commits through every stage.

```bash
export MODEL=Qwen/Qwen2.5-3B
export MODEL_REV=3aab1f1954e9cc14eb9509a215f9e5ca08227a9b
export DATA_REV=514de084fa2955eededf1dd6772cf7fae0675780
export BASE=conflictqa
export ROOT=data/conflicting_results_Qwen2.5-3B_conflictqa
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false

python -m pip install -r requirements-mi.txt
```

### 1. Generate one base-dataset behavior split

Base-dataset names are now included in output directories by default, avoiding
the upstream model-only path collision.

```bash
python -m data_prep.prepare_behavior_splits \
  --gen-model-id "$MODEL" \
  --revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --dataset-revision "$DATA_REV" \
  --datasets "$BASE" \
  --scenarios conflicting \
  --device mps \
  --limit-rows 200 \
  --max-new-tokens 20
```

The behavior CSV carries the effective model, tokenizer and dataset commits,
plus the source CSV SHA-256.

### 2. Select MechLight heads

The selector now accepts MPS and writes, for every row, its requested and
effective model/tokenizer revisions, explicit target side, resolved layer
search, tokenization policy, input/prompt hashes, source index, selected
answer-token id and alternative-token id. CUDA is faster if available;
MPS/CPU use float32. The same full Hugging Face model identifier and pinned
revision are passed to both the HF configuration loader and TransformerLens;
the loader identifier is frozen in the output and checked downstream.

```bash
python -m mi_heads.generate_heads \
  --model "$MODEL" \
  --revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --dataset conflicting \
  --base-dataset "$BASE" \
  --data-root ./data \
  --device mps \
  --max-rows 200
```

### 3. Generate first-token MI highlights

```bash
python -m explanation_generation.run_explanations \
  --model "$MODEL" \
  --revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --dataset conflicting \
  --base-dataset "$BASE" \
  --method mi \
  --data-root ./data \
  --device mps \
  --max-instance-number 200

export ATTR=$(ls -t "$ROOT"/mi/context_attr_*_Qwen2.5-3B.json | head -1)
```

The generator uses the final prompt query, which defines generation step zero.
It refuses stale explanation schemas, changed or unversioned MI-head files,
prompt/row misalignment, heads outside the frozen layer search, and mixed model
revisions. The case contract verifies that the head selector's candidate and
alternative token ids equal the receiver and donor answer-token ids. The greedy
first generated token can differ when a model starts with framing text.
The corrected Qwen2 `attn` adapter implements direct-logit head selection for
an engineering smoke test, but approved cases require `mi`.

### 4. Build the effect-blind caliper-2 cases

```bash
python -m causal_evaluation.build_cases \
  --dataset conflicting \
  --instance context \
  --behavior-csv "$ROOT/change_to_context_file.csv" \
  --attributions "$ATTR" \
  --model "$MODEL" \
  --model-revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --method mi \
  --top-k 5 \
  --max-neighbor-distance 8 \
  --max-control-distance-gap 2 \
  --selection-seed 42 \
  --output data/causal_cases/qwen25_conflictqa_mi_caliper2/cases.pending.jsonl
```

The builder writes `cases.pending.jsonl`, `review.csv`, and
`selection_summary.json`. The summary contains input hashes and every
reason-coded exclusion. `--max-neighbor-distance 8` defines which highlighted
words receive the `nearby_descriptor_*` category; it does not discard more
distant RQ3 failures. Every review row contains `pending_case_sha256`, binding
the sheet to the exact frozen prompt, sites, top-5 and provenance. Selection
never reads patch effects.

### 5. Review before seeing patch results

In `review.csv`, inspect the full receiver and donor prompts, correct the
category if necessary, and set only the decision fields below. Do not edit
`pending_case_sha256` or the frozen prompt/site/provenance columns.

```text
review_status = approved | rejected
semantic_category_review = pass | fail
donor_fluency_review = pass | fail
control_match_review = pass | fail
```

Then freeze the completed sheet:

```bash
python -m causal_evaluation.apply_reviews \
  --cases data/causal_cases/qwen25_conflictqa_mi_caliper2/cases.pending.jsonl \
  --review-csv data/causal_cases/qwen25_conflictqa_mi_caliper2/review.csv \
  --reviewer "Felix Borck" \
  --approved-only \
  --output data/causal_cases/qwen25_conflictqa_mi_caliper2/cases.approved.jsonl
```

Approval requires all three checks, blindness to patch results, same occurrence,
equal positive causal exposure, distance gap at most two, explanation schema
v3 and head-selection schema v1,
first-token targeting, matching head-selection target ids, frozen head search
and input hashes, pinned 40-character model/tokenizer/dataset commits, and
matching effective revisions.
Applying the sheet verifies `pending_case_sha256` and writes a second
`review_surface_sha256`; later changes to any reviewed case field invalidate
approval.

### 6. Run layerwise patching on MPS

```bash
python -m causal_evaluation.run_patching \
  --model "$MODEL" \
  --revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --device mps \
  --torch-dtype float32 \
  --cases data/causal_cases/qwen25_conflictqa_mi_caliper2/cases.approved.jsonl \
  --layers auto-six-plus-last \
  --bootstrap-n 1000 \
  --output-dir results/causal_highlights/qwen25_conflictqa_mi_caliper2
```

For a code-only smoke test, use a pending manifest and add
`--allow-pending-review`. Such output receives `run_status=EXPLORATORY` and
`evidence_tier=exploratory`, never `PASS`.

## Exact-distance structural diagnostic

To verify the incompatibility directly, build to a separate diagnostic path:

```bash
python -m causal_evaluation.build_cases \
  --dataset conflicting \
  --instance context \
  --behavior-csv "$ROOT/change_to_context_file.csv" \
  --attributions "$ATTR" \
  --model "$MODEL" \
  --model-revision "$MODEL_REV" \
  --tokenizer-revision "$MODEL_REV" \
  --method mi \
  --top-k 5 \
  --max-neighbor-distance 8 \
  --max-control-distance-gap 0 \
  --selection-seed 42 \
  --output data/causal_cases/qwen25_conflictqa_mi_exact_diagnostic/cases.pending.jsonl
```

With a real gold divergence and equal causal exposure this tier should produce
no eligible control. The builder still writes its exclusion summary and exits
with status 1 because zero runnable cases is normally a failure; that nonzero
exit is expected for this diagnostic. Do not approve gap-zero cases under the
caliper-2 confirmatory contract.

## Outputs and validity gates

Every patch run writes:

```text
patch_rows.csv
summary.json
skips.json
run_manifest.json
```

`PASS` requires at least one nonempty case result, no skipped cases, finite
margins, a numerically null self-patch, a numerically null final-layer
structural control, inclusion of the final layer plus at least two non-final
layers, and a positive non-final gold-anchor effect in at least 80% of cases.
For confirmatory runs, the null tolerance is frozen at `1e-5` and the
gold-anchor threshold at `0.8`; changing either requires the explicit
exploratory flag. A run with skips is `WARN`, never `PASS`. Artifacts include case
hashes, git revision, source hashes, model/tokenizer revisions, device, dtype,
arguments and output hashes.

If fewer than ten strict approved cases survive, report the run as a
feasibility pilot. Do not loosen matching rules after inspecting effects.

## Interpretation boundary

A positive highlight-minus-control effect supports answer-relevant causal
information at that token state under this donor swap. It does not establish
that the highlight is complete, that the explanation-producing attention head
is itself causal, or that the result generalizes beyond the selected RQ3
failures.

## Code provenance

The activation-patching design and initial case schema are adapted from
AoM_CPT commit `1dc727d`, copyright (c) 2026 Felix Borck, under the MIT License.
See `causal_evaluation/LICENSE` and `causal_evaluation/NOTICE`. The license is
scoped to the extension and does not alter the licensing status of unrelated
upstream files.
