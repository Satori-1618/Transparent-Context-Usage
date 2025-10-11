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
# Create an ArgumentParser object
parser = argparse.ArgumentParser()
#
## Define command-line arguments
parser.add_argument('--model', help='word to search')
args = parser.parse_args()

torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = args.model
model = HookedTransformer.from_pretrained(model_name, device = device)

def get_tuning_data_gt(path = f'../criteria/{model_name}_abs_icl_country_decoded_with_answers.json'):
    with open(path, 'r') as f:
        all_rank = json.load(f)
    for k, v in all_rank.items():
        if len(v)< 20:
            end = len(v)
        else:
            end = 20
        sampled= []
        while len(sampled) < end:
            pick = v[random.choice(range(len(v)))]
            if pick['gt_correct'] == 1:
                sampled.append(pick)
        all_rank[k] = sampled
    with open(f'../data/sampled_data/{model_name}_tuning_set_gt_head.json', 'w') as f:
        json.dump(all_rank, f)


def get_tuning_data_ct(path = f'../criteria/{model_name}_abs_icl_country_decoded_with_answers.json'):
    with open(path, 'r') as f:
        all_rank = json.load(f)

    for k, v in all_rank.items():
        if len(v)< 20:
            end = len(v)
        else:
            end = 20
        sampled= []
        while len(sampled) < end:
            pick = v[random.choice(range(len(v)))]
            if pick['correct'] == 1:
                sampled.append(pick)
        all_rank[k] = sampled
    with open(f'../data/sampled_data/{model_name}_tuning_set_ct_head.json', 'w') as f:
        json.dump(all_rank, f)
        
get_tuning_data_gt()
get_tuning_data_ct()