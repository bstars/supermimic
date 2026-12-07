import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul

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


def quat_integrate(quat: torch.Tensor, angle_axis):
    """
    :param quat: base quaternion, [..., 4]
    :param angle_axis: angular velocity * dt in body frame, [..., 3]
    """

    angle = torch.linalg.vector_norm(angle_axis, dim=-1) + 1e-7 # [...,]
    half_angle = 0.5 * angle    # [...,]
    axis = angle_axis / angle[...,None] # [..., 3]
    dq = torch.cat([
        torch.cos(half_angle)[..., None],
        torch.sin(half_angle)[..., None] * axis    
    ], dim=-1)
    qnext = quat_mul(quat, dq)
    return F.normalize(qnext, p=2, dim=-1, eps=1e-7)

    
