import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


def construct_mlp(dims, zero_final_layer=False):
    layers = []
    
    for i in range(len(dims) - 2):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        layers.append(nn.ELU())

    final_layer = nn.Linear(dims[-2], dims[-1])
    
    if zero_final_layer:
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
    
    layers.append(final_layer)
    
    return nn.Sequential(*layers)

