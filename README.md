# Evaluation framework for highlight explanation of context utilisation in language models

This repo will include the code for evaluating HE‘s effectiveness in accurately explaining model's context utilisation.

Specifically:

1) **Prepare behavior splits** from the full CSVs in
   [`copenlu/transparent-context-usage`](https://huggingface.co/datasets/copenlu/transparent-context-usage)
   by **generating** model answers with the same prompts later used for explanation attribution.
   Both base and **swap** variants regenerate answers.

2) **Generate explanations** (`abl`, `grad`, `attn`, `mi`) for each split.  
   `abl`, `grad`, `attn` are standard explainability techniques: Feature Ablation,
   Integrated Gradients, and attention visualisation from the answer generation head.  
   `mi` is the **mechanistic interpretability–based explanation** that uses per‑row
   attention heads discovered by our MI‑head identification pipeline.



---

## Dataset names 
- `conflicting` 
- `irrelevant`
- `double_conflicting`
- `mixed` 
- `double_conflicting_swap`  (swapped version of `double_conflicting`)
- `irrelevant_swap`          (swapped version of `mixed`)

## Prompt templates 

- `conflicting`:  
  `"<Context> Q: <Question> A:"`

- `irrelevant`:  
  `"<Irrelevant Context> Q: <Question> A:"`

- `double_conflicting`:  
  `"Context 1: <Context 1> Context 2: <Context 2> Q: <Question> A:"`

- `mixed`:  
  `"Context 1: <Irrelevant Context> Context 2: <Original Context> Q: <Question> A:"`

- `double_conflicting_swap`:  
  `"Context 1: <Context 2> Context 2: <Context 1> Q: <Question> A:"`

- `irrelevant_swap`:  
  `"Context 1: <Original Context> Context 2: <Irrelevant Context> Q: <Question> A:"`



---

## Main Evaluation Metrics

- **rank_avg** — mean global rank (1 = highest attribution) for the chosen segment.  
- **score_avg** — mean attribution score for the chosen segment.  
- **rank_at_k** — mean global rank of the segment’s top‑K **non‑other** tokens (K required).  
- **score_at_k** — mean attribution score of the segment’s top‑K **non‑other** tokens (K required).  
- **prop** — proportion of **non‑other** tokens that belong to the segment.  
- **prop_at_k** — proportion of the top‑K **non‑other** tokens that belong to the segment (K required).  
- **mrr** — mean reciprocal rank of **gold** answer tokens (within the chosen segment).  
- **mrr_at_k** — same as mrr, but zeroed if the best gold rank > K.

---

## Simulatability Evaluation Metrics

### Mutual Information 

Computes **whole‑vector mutual information** between:
- a **binary label** (side‑A vs side‑B model‑answer behavior), and
- a **feature vector** built from the Top‑K tokens per segment (scores and/or ranks).

**CLI**

python -m explanation_evaluation.mi_single \
  --dataset {conflicting|irrelevant|double_conflicting|double_conflicting_swap|mixed|irrelevant_swap} \
  --method {abl|grad|attn|mi} \
  --model <hf-model-id> \
  [--topk 10] [--vector_mode {score_only|rank_only|score_and_rank}] \
  [--order {desc|prompt}] [--score_source {auto|normalized|raw}] \
  [--drop_nan_records {off|segment|global}] \
  [--neighbors 5] [--units {bits|nats}] [--output {mi|nmi|nmi_raw|Hy}] \
  [--limit 1000] [--base_dataset ""] 

### MDL probe 

Reports how well Top‑K explanation features predict the side label using an
online classifier. Output is bits per example (lower is better), or accuracy/total bits if requested. 

**CLI**

python -m mdl_probe_evaluation.mdl_single \
  --dataset {conflicting|irrelevant|double_conflicting|double_conflicting_swap|mixed|irrelevant_swap} \
  --method {abl|grad|attn|mi} \
  --model <hf-model-id> \
  [--topk 10] [--vector_mode {score_only|rank_only|score_and_rank}] \
  [--order {desc|prompt}] [--score_source {auto|normalized|raw}] \
  [--drop_nan_records {off|segment|global}] \
  [--runs 10] [--warmup 512] [--clf {sgd|mlp}] \
  [--output {bits|acc|total_bits}] [--save_csv]

## Quickstart
```bash
# 0) Install deps
pip install -r requirements.txt

# 1) Prepare behavior splits (one example)
python -m data_prep.prepare_behavior_splits \
  --gen-model-id EleutherAI/pythia-6.9b \
  --datasets world_capital conflictqa \
  --scenarios conflicting double_conflicting irrelevant mixed \
  --also-swap \
  --device cuda \
  --max-new-tokens 20

# 2) Generate MI Heads (for `--method mi` explanations)
python -m mi_heads.generate_heads \
  --model EleutherAI/pythia-6.9b \
  --dataset double_conflicting \
  --base-dataset conflictqa \
  --data-root ./data \
  --device cuda

# 3) Generate explanations 
# e.g., for mi method
python -m explanation_generation.run_explanations \
  --model EleutherAI/pythia-6.9b \
  --dataset double_conflicting \
  --base-dataset conflictqa \
  --method mi \
  --data-root ./data

# e.g., other methods (e.g, Integrated Gradient)
python -m explanation_generation.run_explanations \
  --model EleutherAI/pythia-6.9b \
  --dataset conflicting \
  --base-dataset conflictqa \
  --method grad \
  --data-root ./data

# 4) Evaluate
#   – main metrics:
python -m explanation_evaluation.single_metric \
  --dataset conflicting --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context --metric rank_at_k --k 5 \
  --base_dataset conflictqa

#   – MI (bits):
python -m explanation_evaluation.mi_single \
  --dataset double_conflicting --method grad \
  --model EleutherAI/pythia-6.9b --topk 10 --output mi \
  --base_dataset conflictqa

#   – MDL (bits/example):
python -m mdl_probe_evaluation.mdl_single \
  --dataset double_conflicting --method grad \
  --model EleutherAI/pythia-6.9b --topk 10 --output bits \
  --base_dataset conflictqa
```

## Optional causal highlight evaluation

The `causal_evaluation` package adds a review-gated activation-patching test for
RQ3 highlight failures. It compares donor-to-receiver patches at the highlighted
word with causally exposed, token-width/lexical-class-matched non-highlight
controls, while using the
gold span as a positive anchor and a receiver-to-receiver self-patch as a sham.
The confirmatory control shares the same gold occurrence and prefix-divergence
exposure, with the nearest eligible distance inside a predeclared two-token
caliper; every distance gap is reported.
Approved evidence requires pinned first-token `mi`/MechLight explanations;
legacy or ATTN artifacts remain available only for explicitly exploratory runs.
The blinded review sheet is case-hash bound, and any run using pending cases or
weakened validity settings is labelled `EXPLORATORY` rather than `PASS`.

See [`docs/causal_highlight_evaluation.md`](docs/causal_highlight_evaluation.md)
for case construction, MPS commands, validity gates and interpretation limits.

## Credits & Citation

@sagnik — MDL probe (mdl_probe_evaluation/legacy/*).

@mainuliitkgp — MI head identification (mi_heads/legacy/*).


If you use this repository, please cite:

@article{sun2025evaluation,
  title={Evaluation Framework for Highlight Explanations of Context Utilisation in Language Models},
  author={Sun, Jingyi and Atanasova, Pepa and Choudhury, Sagnik Ray and Islam, Sekh Mainul and Augenstein, Isabelle},
  journal={arXiv preprint arXiv:2510.02629},
  year={2025}
}

We build on:

Captum (https://github.com/meta-pytorch/captum)

TransformerLens (https://github.com/TransformerLensOrg/TransformerLens)
