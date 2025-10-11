import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import einops
from fancy_einsum import einsum
import random
from pathlib import Path
import plotly.express as px
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from functools import partial
import circuitsvis as cv

import transformer_lens
import transformer_lens.utils as utils
from transformer_lens.hook_points import (
    HookedRootModule,
    HookPoint,
)  # Hooking utilities
from transformer_lens import HookedTransformer, HookedTransformerConfig, FactoredMatrix, ActivationCache
from numpy.linalg import norm
from pprint import pprint

import argparse
import json
import pickle


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True

        print(f'There are {torch.cuda.device_count()} GPU(s) available.')
    else:
        print('No GPU available, using the CPU instead.')

def load_data(args):
    if args.dataset == "world_capital_sampled":
        with open(args.data_dir + f'{args.model_name}_sampled_memory_generation.json', 'r') as f:
            memory_data = json.load(f)
        with open(args.data_dir + f'{args.model_name}_sampled_context_generation.json', 'r') as f:
            context_data = json.load(f)
        
        ## merged_data: {bin_num: [examples]}
        merged_data = {}
        for key in memory_data.keys():
            merged_data[key] = memory_data[key] + context_data[key]

        ## data: [examples], combining all the bins
        data = []
        for key in merged_data:
            data.extend(merged_data[key])
        return data
    elif args.dataset == "world_capital_all":
        pass
    elif args.dataset == "counterfactual":
        pass
    else:
        pass

def get_head_index(logits_diff):
    # Convert the 1D index to 2D indices
    l = logits_diff.shape[1]
    diff = logits_diff.flatten()
    max_index = torch.topk(diff, k = 1)
    min_index = torch.topk(diff, k = 1, largest = False)
    # Convert the 1D index to 2D indices
    return {'pos': [[i//l, i% l] for i in max_index[1]],
            'neg': [[i//l, i% l] for i in min_index[1]]}

def residual_stack_to_logit_diff(logit_diff_directions, residual_stack, cache):
    scaled_residual_stack = cache.apply_ln_to_stack(residual_stack, layer = -1, pos_slice=-1)
    return einsum("... batch d_model, batch d_model -> ...", scaled_residual_stack, logit_diff_directions)

def get_logit_difference(tokens, logit_diff_directions, model):
    
    per_batch_difference = []
    for idx, t in enumerate(tokens):
        original_logits, cache = model.run_with_cache(t)
        ## final_token_residual_stream: residual stream till last layer for the last token, as last token encodes all the contextual information
        final_token_residual_stream = cache["resid_post", -1][:, -1, :]
        scaled_final_token_residual_stream = cache.apply_ln_to_stack(final_token_residual_stream, layer = -1, pos_slice=-1)
        ## per_head_residual: projection of attention head in the output matrix, shape: (num_of_layer*num_of_per_heads_per_layer) * 1 * d_model
        per_head_residual, labels = cache.stack_head_results(layer=-1, pos_slice=-1, return_labels=True) 
        ## per_head_logit_diffs: dot value of attention projection to unembedding vector difference, shape: (num_of_layer*num_of_per_heads_per_layer)
        per_head_logit_diffs = residual_stack_to_logit_diff(torch.unsqueeze(logit_diff_directions[idx], 0), per_head_residual, cache)
        ## per_head_logit_diffs: score for each head for each layer, shape: num_layer * number_head_per_layer
        per_head_logit_diffs = einops.rearrange(per_head_logit_diffs, "(layer head_index) -> layer head_index", layer=model.cfg.n_layers, head_index=model.cfg.n_heads)
        per_batch_difference.append(per_head_logit_diffs.tolist())

    return per_batch_difference, labels 

def get_batch_data(sample_gt, batch_size, model):
    
    data = sample_gt
    batch_data = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        batch_data.append(batch)

    prompts= [sample['inputs'] for sample in sample_gt]
    batch_prompts = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        batch_prompts.append(batch)

    
    ct_answers = [sample['targets'][0] for sample in sample_gt]
    batch_ct_answers = []
    for i in range(0, len(ct_answers), batch_size):
        batch = ct_answers[i:i+batch_size]
        batch_ct_answers.append(batch)


    gt_answers = [sample['targets'][1] for sample in sample_gt]
    batch_gt_answers = []
    for i in range(0, len(gt_answers), batch_size):
        batch = gt_answers[i:i+batch_size]
        batch_gt_answers.append(batch)
    

    ## answer_tokens: [toke_id of first token of context answer; toke_id of first token of memory answer], shape: batch_size * 2
    answer_tokens = torch.stack([torch.stack([model.to_tokens(sample['targets'][0])[0][1],
                model.to_tokens(sample['targets'][1])[0][1]]) for sample in sample_gt])
    batch_answer_tokens = []
    for i in range(0, len(answer_tokens), batch_size):
        batch = answer_tokens[i:i+batch_size]
        batch_answer_tokens.append(batch)


    batch_answer_residual_directions = []
    batch_logit_diff_directions = []
    for i in batch_answer_tokens:
        ## answer_residual_directions: unembedding vector for the context/memory answer, shape: batch_size * 2 * d_model
        answer_residual_directions = model.tokens_to_residual_directions(i) 
        batch_answer_residual_directions.append(answer_residual_directions)
        ## logit_diff_directions: difference in unembedding vector to get logit difference, shape: batch_size * 1 * d_model
        logit_diff_directions = answer_residual_directions[:, 0] - answer_residual_directions[:, 1]
        batch_logit_diff_directions.append(logit_diff_directions)
    

    tokens =  [model.to_tokens(i, prepend_bos = False).cuda() for i in prompts]
    batch_tokens = []
    for i in range(0, len(tokens), batch_size):
        batch = tokens[i:i+batch_size]
        batch_tokens.append(batch)
    
    return batch_data, batch_prompts, batch_tokens, batch_ct_answers, batch_logit_diff_directions


def generate_score(args, model):
    
    batch_size = args.batch_size

    ## data: [example]
    ## example: {'inputs': context and question , 'targets': [context_answer, memory_answer], 'decoded': generated answer}
    data = load_data(args)

    batch_data, batch_prompts, batch_tokens, batch_icl_answers, batch_logit_diff_directions = get_batch_data(data, batch_size, model)
    
    all_example = []
    all_logit_difference = []
    
    for idx, i in enumerate(batch_prompts):
        ## data: batch_size * example
        ## batch_prompts: batch_size * context and question
        ## batch_tokens: batch_size * tokenized(contxet and question)
        ## batch_icl_answers: batch_size * context answer
        ## batch_logit_diff_directions: batch_size * 1 * d_model
        data, prompts, tokens, icl_answers, logit_diff_directions = batch_data[idx], batch_prompts[idx], batch_tokens[idx], batch_icl_answers[idx], batch_logit_diff_directions[idx]
        per_batch_difference, labels = get_logit_difference(tokens, logit_diff_directions, model)
        all_logit_difference.extend(per_batch_difference)
        all_example.extend(data)

    return all_example, all_logit_difference, labels
        

def main(args):

    torch.set_grad_enabled(False)
    device = args.device
    model_name = args.model_name
    model = HookedTransformer.from_pretrained(model_name, device = device)

    all_example, all_logit_difference, head_labels = generate_score(args, model)

    with open(args.output_dir + f'{args.dataset}_{args.model_name}_all_example.pkl', 'wb') as f:
        pickle.dump(all_example, f)  

    with open(args.output_dir + f'{args.dataset}_{args.model_name}_all_logit_difference.pkl', 'wb') as f:
        pickle.dump(all_logit_difference, f)  

    with open(args.output_dir + f'{args.model_name}_head_labels.pkl', 'wb') as f:
        pickle.dump(head_labels, f)  

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="pythia-1.4b")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (cuda or cpu)")
    parser.add_argument("--dataset", type=str, default="world_capital_sampled")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument("--data_dir", type=str, default="./dataset/world_capital/")
    parser.add_argument("--output_dir", type=str, default="./results/")
    args = parser.parse_args()
    print(args)

    set_seed(args)

    main(args)

