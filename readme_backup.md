# Evaluation framework for highlight explanation of context utilisation in language models

This repo will include the code for evaluating HE‘s effectiveness in accurately explaining model's context utilisation.

Specifically:

1) **Prepare behavior splits** from the full CSVs in
   [`copenlu/transparent-context-usage`](https://huggingface.co/datasets/copenlu/transparent-context-usage)
   by **generating** model answers with the same prompts later used for explanation attribution.
   Both base and **swap** variants regenerate answers.

2) **Generate explanations** (`abl`, `grad`, `attn`, `mi`) for each split.
   `abl`, `grad`, `attn` stands for the explainability techniques: Feature ablation, Integrated Gradients, and Attention visualisation from the answer generation head
   `mi` stands for the mechanistic interpretability(MI)-based explanation, using the attention head from the MI method.

3) **Evaluate explanations using various metrics **
### Dataset names 
- `conflicting` 
- `irrelevant`
- `double_conflicting`
- `mixed` 
- `double_conflicting_swap`  (swapped version of `double_conflicting`)
- `irrelevant_swap`  (swapped version of `mixed`)

### Prompt templates (exactly shared by prep + generation)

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

> The **swap** variants regenerate answers with the swapped prompts above.

### Main Evaluation Metrics

rank_avg — mean rank (1 = highest attribution) for the chosen segment.

score_avg — mean attribution score for the chosen segment.

rank_at_k — mean rank of the segment’s top‑K non‑other tokens (K required).

score_at_k — mean attribution score of the segment’s top‑K non‑other tokens (K required).

prop — proportion of non‑other tokens that belong to the segment.

prop_at_k — proportion of the top‑K non‑other tokens that belong to the segment (K required).

mrr — mean reciprocal rank of gold answer tokens (for the chosen segment).

mrr_at_k — same as mrr, but zeroed if the best gold rank > K.

### Simulatability Evaluation Metrics
Mutual information:
computes whole‑vector mutual information between: a binary label (side‑A vs side‑B model answer behavior), and
a feature vector built from the Top‑K tokens per segment

Mdl probe:


---

## Quickstart

```bash
# 0)
pip install -r requirements.txt

# 1) Prepare behavior splits (one example)
python -m data_prep.prepare_behavior_splits \
  --gen-model-id EleutherAI/pythia-6.9b \
  --datasets world_capital conflictqa \
  --scenarios conflicting double_conflicting irrelevant mixed \
  --also-swap \
  --device cuda \
  --max-new-tokens 20


# 2) Generate explanations (e.g., Integrated Gradients) for conflicting

### Generate MI Heads (for `--method mi` explanations)

Before you can run `--method mi`, generate the per‑row head IDs:

python -m mi_heads.generate_heads \
  --model EleutherAI/pythia-6.9b \
  --dataset double_conflicting \
  --data-root ./data \
  --device cuda \
  --topk 10 --batch-size 2

and then generate explanations:
python -m explanation_generation.run_explanations \
  --model EleutherAI/pythia-6.9b \
  --dataset double_conflicting \
  --method mi \
  --data-root ./data


for generating other explanations:

python -m explanation_generation.run_explanations \
  --model EleutherAI/pythia-6.9b \
  --dataset conflicting \
  --method grad \
  --data-root ./data

# 3) Evaluate a single number
#    (avg rank@5 tokens for the ‘context’ instances)
command examples for main metrics:

python -m explanation_evaluation.single_metric \
  --dataset conflicting \
  --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context \
  --metric rank_at_k --k 5


# Average rank of target segenment tokens (lower is better)
python -m explanation_evaluation.single_metric \
  --dataset conflicting --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context --metric rank_avg

# Average attribution score
python -m explanation_evaluation.single_metric \
  --dataset irrelevant --method attn \
  --model Qwen/Qwen2.5-7B \
  --segment irrel_ctx --metric score_avg

# Top-K rank and score
python -m explanation_evaluation.single_metric \
  --dataset double_conflicting_swap --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context2 --metric rank_at_k --k 10

python -m explanation_evaluation.single_metric \
  --dataset irrelevant_swap --method abl \
  --model EleutherAI/pythia-2.8b \
  --segment orig_ctx --metric score_at_k --k 5

# Average proportion of target segment tokens (higher is better)
python -m explanation_evaluation.single_metric \
  --dataset double_conflicting \
  --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context1 \
  --metric prop

python -m explanation_evaluation.single_metric \
  --dataset mixed \
  --method abl \
  --model EleutherAI/pythia-2.8b \
  --segment orig_ctx \
  --metric prop_at_k --k 5
  
# Gold-only: MRR and MRR@K
python -m explanation_evaluation.single_metric \
  --dataset mixed --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment orig_ctx --metric mrr

python -m explanation_evaluation.single_metric \
  --dataset double_conflicting --method grad \
  --model EleutherAI/pythia-6.9b \
  --segment context1 --metric mrr_at_k --k 5


command examples for simulators:
### Mutual information:
python -m explanation_evaluation.mutual_information \
  --dataset {conflicting|irrelevant|double_conflicting|double_conflicting_swap|mixed|irrelevant_swap} \
  --method {abl|grad|attn|mi} \
  --model <hf-model-id> \
  [--topk 10] [--vector_mode {score_only|rank_only|score_and_rank}] \
  [--order {desc|prompt}] [--score_source {auto|normalized|raw}] \
  [--drop_nan_records {off|segment|global}] \
  [--neighbors 5] [--units {bits|nats}] [--output {mi|nmi|nmi_raw|Hy}] \
  [--limit 1000] [--base_dataset ""]

# MI in bits for double_conflicting attributions from Integrated Gradients
python -m explanation_evaluation.mi_single \
  --dataset double_conflicting \
  --method grad \
  --model EleutherAI/pythia-6.9b \
  --topk 10 --vector_mode score_only --units bits --output mi

# Normalized MI (in [0,1]) for mixed using ablation, Top-5, scores+ranks, kNN=7
python -m explanation_evaluation.mi_single \
  --dataset mixed \
  --method abl \
  --model Qwen/Qwen2.5-7B \
  --topk 5 --vector_mode score_and_rank \
  --neighbors 7 --output nmi

# MI in nats for irrelevant_swap using MI-based explanations
python -m explanation_evaluation.mi_single \
  --dataset irrelevant_swap \
  --method mi \
  --model EleutherAI/pythia-2.8b \
  --topk 15 --vector_mode score_only --units nats --output mi

# Capture the value in a shell variable (e.g., for sweeps)
VAL=$(python -m explanation_evaluation.mi_single \
  --dataset double_conflicting --method grad \
  --model EleutherAI/pythia-6.9b --topk 10)
echo "MI(bits) = $VAL"

### mdl probe:

## MDL‑Probe Evaluation (single number)

`mdl_probe_evaluation/mdl_single.py` reports how well **Top‑K explanation features** predict the **side label** (A vs B JSON) using **prequential MDL** (online logistic regression). It shares the same feature policy as `mi_single.py` (Top‑K, non‑other tokens; dual‑context concatenation).

**CLI**
```bash
python -m mdl_probe_evaluation.mdl_single \
  --dataset {conflicting|irrelevant|double_conflicting|double_conflicting_swap|mixed|irrelevant_swap} \
  --method {abl|grad|attn|mi} \
  --model <hf-model-id> \
  [--topk 10] [--vector_mode {score_only|rank_only|score_and_rank}] \
  [--order {desc|prompt}] [--score_source {auto|normalized|raw}] \
  [--drop_nan_records {off|segment|global}] \
  [--runs 10] [--warmup 512] [--clf {sgd|mlp}] \
  [--output {bits|acc|total_bits}] [--save_csv]


# Bits/Example (lower is better)
python -m mdl_probe_evaluation.mdl_single \
  --dataset double_conflicting --method grad \
  --model EleutherAI/pythia-6.9b --topk 10 --output bits --save_csv

# Accuracy as the single number
python -m mdl_probe_evaluation.mdl_single \
  --dataset mixed --method abl \
  --model Qwen/Qwen2.5-7B --topk 5 --vector_mode score_and_rank --output acc
