import torch
from torch import nn

from utils import construct_mlp


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            construct_mlp(
                [input_dim] + hidden_dims + [output_dim], zero_final_layer=False
            ),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


class PolicyNetwork(nn.Module):
    """
    Policy inputs:
        Goal (reference motion and relative position/orientation) encoded
        History of proprioception
    """
    def __init__(self, latent_dim, proprio_H, proprio_dim, hidden_dims, action_dim):
        super().__init__()
        self.proprio_H = proprio_H
        self.net = construct_mlp(
            dims=[latent_dim + proprio_H * proprio_dim] + hidden_dims + [action_dim],
            zero_final_layer=False
        )

    def forward(self, latent: torch.Tensor, proprio: torch.Tensor):
        """
        :param latent: [..., latent_dim]
        :param proprio: [..., proprio_H, proprio_dim]
        """
        action = self.net(
            torch.cat([latent, proprio.flatten(start_dim=-2)],dim=-1)
        )
        return action

class CriticNetwork(nn.Module):
    """
    Critic inputs:
        Goal (reference motion and relative position/orientation) encoded]
        rep_state
        sim_ctx
    """
    def __init__(self, goal_dim, rep_state_dim, sim_ctx_dim, hidden_dims):
        super().__init__()
        self.net = construct_mlp(
            dims=[goal_dim+rep_state_dim+sim_ctx_dim] + hidden_dims + [1],
            zero_final_layer=False
        )

    def forward(self, goal: torch.Tensor, rep_state: torch.Tensor, sim_ctx: torch.Tensor):
        x = torch.cat([goal, rep_state, sim_ctx], dim=-1)
        return self.net(x).squeeze(-1)


