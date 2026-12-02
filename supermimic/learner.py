import torch
from torch import nn

from supermimic.dynamics import GenCoordDynamics, DynamicsNetwork

class SuperMimicLearner():
    def __init__(self, num_joints, dt, decimation):

        self.dynamics = GenCoordDynamics(num_joints, dt, decimation)



    def model_loss(self, gt_rep_state, gt_aux_state, pred_rep_state, pred_aux_state):
        _, _, _, _, gt_joint_pos, gt_joint_vel = self.dynamics.decompose_rep_state(gt_rep_state)
        _, _, _, _, pred_joint_pos, pred_joint_vel = self.dynamics.decompose_rep_state(pred_rep_state)
        pass