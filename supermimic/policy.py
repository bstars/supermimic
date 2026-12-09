import torch
from torch import nn

from supermimic.utils import construct_mlp


class PolicyNetwork(nn.Module):
    """
    
    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L346
    """

    def __init__(self, input_dim, output_dim, hidden_dims):
        super().__init__()
        self.net = construct_mlp(
            dims=[input_dim] + hidden_dims + [output_dim], zero_final_layer=True
        )

    def forward(self, obs:torch.Tensor):
        return self.net(obs)