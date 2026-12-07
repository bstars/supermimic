import torch
from torch import nn
from mjlab.utils.lab_api.math import quat_inv, quat_mul, axis_angle_from_quat

from supermimic.dynamics import GenCoordDynamics, DynamicsNetwork

class SuperMimicLearner():
    def __init__(self, num_joints, dt, decimation):

        self.dynamics = GenCoordDynamics(num_joints, dt, decimation)



    def model_loss(self, gt_rep_state, gt_aux_state, pred_rep_state, pred_aux_state):
        """
        :param gt_rep_state: [..., rep_state_dim]
        :param gt_aux_state: [..., aux_state_dim]
        :param pred_rep_state: [..., rep_state_dim]
        :param pred_aux_state: [..., aux_state_dim]
        For example, [...] can be [T, batch]

        For rotation difference, we represent the rotation difference in angle-axis rather than rotation matrix
        """
        _, _, _, _, gt_joint_pos, gt_joint_vel = self.dynamics.decompose_rep_state(gt_rep_state)
        _, _, _, _, pred_joint_pos, pred_joint_vel = self.dynamics.decompose_rep_state(pred_rep_state)
        gt_root_pos_w, gt_root_quat_w = self.dynamics.decompose_aux_state(gt_aux_state)
        pred_root_pos_w, pred_root_quat_w = self.dynamics.decompose_aux_state(pred_aux_state)

        root_pos_mse = torch.square(pred_root_pos_w - gt_root_pos_w).mean()
        joint_pos_mse = torch.square(pred_joint_pos - gt_joint_pos).mean()
        joint_vel_mse = torch.square(pred_joint_vel - gt_joint_vel).mean()

        quat_diff = quat_mul(
            quat_inv(gt_root_quat_w), pred_root_quat_w
        )
        quat_diff = axis_angle_from_quat(quat_diff)
        root_quat_mse = torch.square(quat_diff).mean()


        n = self.dynamics.num_joints
        loss = (
            root_pos_mse * (3 / 0.01 ** 2)
            + root_quat_mse * (3 / 0.02 ** 2)
            + joint_pos_mse * (n / 0.1 ** 2)
            + joint_vel_mse * (n / 3.14 ** 2)
        )
        return loss