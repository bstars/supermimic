
import torch
from torch import nn
from mjlab.utils.lab_api.math import quat_inv, quat_mul, axis_angle_from_quat, quat_apply, quat_apply_inverse
from tensordict import TensorDict

from tasks.motion_tracking.commands import MotionCommandTerm
from utils import construct_mlp, quat_integrate


class GenCoordDynamics(nn.Module):
    """
    sim_ctx: [friction_coef, torso_com_offset, encoder_bias]
    Proprio: [root_ang_vel_b, projected_gravity, joint_pos(rel), joint_vel(rel), last_action]

    Full state: [root_pos_w, root_quat_w, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel]
    Aux state: [root_pos_w, root_quat_w]
    Rep state: [root_z, projected_gravity, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel]
    Prediction: [delta_root_lin_vel_b, delta_root_ang_vel_b, delta_joint_vel] (acceleration * dt in generalized coordinate)
    
    The dynamcis is:
        (aux_state, rep_state, prediction) -> (next_aux_state, next_rep_state)

    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L453

    dt is the full MDP step, dt/decimation is one physics step
    """

    def __init__(self, num_joints, dt, decimation):
        super().__init__()
        self.num_joints = num_joints
        self.full_state_dim = 3 + 4 + num_joints + 3 + 3 + num_joints
        self.aux_state_dim = 3 + 4
        self.rep_state_dim = 1 + 3 + 3 + 3 + num_joints + num_joints
        self.prediction_dim = 3 + 3 + num_joints
        self.dt = dt
        self.decimation = decimation
        self.C = (decimation + 1) / (2 * decimation)

    def decompose_full_state(self, full_state: torch.Tensor):
        """
        Decompose full_state into its component blocks
        :param full_state: [..., full_state_dim]

        :return root_pos_w: [..., 3]
        :return root_quat: [..., 4]
        :return joint_pos: [..., num_joints]
        :return root_lin_vel_w: [..., 3]
        :return root_ang_vel_w: [..., 3]
        :return joint_vel: [..., num_joints]
        """
        offset = 0
        root_pos_w = full_state[..., offset:offset+3]
        root_quat_w = full_state[..., offset+3:offset+7]
        joint_pos = full_state[..., offset+7:offset+7+self.num_joints]

        offset = 7+self.num_joints
        root_lin_vel_w = full_state[..., offset:offset+3]
        root_ang_vel_w = full_state[..., offset+3:offset+6]
        joint_vel = full_state[..., offset+6:offset+6+self.num_joints]

        return root_pos_w, root_quat_w, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel

    def decompose_aux_state(self, aux_state: torch.Tensor):
        """
        Decompose aux_state into its component blocks
        :param aux_state: [..., aux_state_dim]

        :return root_pos_w: [..., 3]
        :return root_quat: [..., 4]
        """
        offset = 0
        root_pos_w = aux_state[..., offset:offset+3]
        root_quat_w = aux_state[..., offset+3:offset+7]
        return root_pos_w, root_quat_w

    def decompose_rep_state(self, rep_state: torch.Tensor):
        """
        Decompose rep_state into its component blocks
        :param rep_state: [..., rep_state_dim]

        :return root_z: [..., 1]
        :return projected_gravity: [..., 3]
        :return root_lin_vel_b: [..., 3]
        :return root_ang_vel_b: [..., 3]
        :return joint_pos: [..., num_joints]
        :return joint_vel: [..., num_joints]
        """
        root_z = rep_state[..., 0:1]
        project_gravity = rep_state[..., 1:4]
        root_lin_vel_b = rep_state[..., 4:7]
        root_ang_vel_b = rep_state[..., 7:10]    
        joint_pos = rep_state[..., 10:10+self.num_joints]
        joint_vel = rep_state[..., 10+self.num_joints:10+self.num_joints*2]
        return root_z, project_gravity, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel

    def decompose_prediction(self, prediction: torch.Tensor):
        """
        Decompose prediction into its component blocks
        :param prediction: [..., prediction_dim]

        :return delta_lin_vel_b: [..., 3]
        :return delta_ang_vel_b: [..., 3]
        :return delta_joint_vel: [..., num_joints]
        """
        delta_root_lin_vel_b = prediction[..., :3]
        delta_root_ang_vel_b = prediction[..., 3:6]
        delta_joint_vel = prediction[..., 6:]

        return delta_root_lin_vel_b, delta_root_ang_vel_b, delta_joint_vel
    
    def full_to_aux(self, full_state: torch.Tensor):
        """
        Extract rep_state from full_state
        :param full_state: [..., full_state_dim]
        :return aux_state: [..., aux_state_dim
        """
        return full_state[..., :7]

    def full_to_rep(self, full_state: torch.Tensor):
        """
        Extract rep_state from full_state
        :param full_state: [..., full_state_dim]
        :return rep_state: [..., rep_state_dim]
        """
        root_pos_w, root_quat_w, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel = self.decompose_full_state(full_state)
        world_down = torch.zeros_like(root_lin_vel_w)
        world_down[..., 2] = -1.0

        z = root_pos_w[..., 2:3]
        projected_gracity = quat_apply_inverse(root_quat_w, world_down)
        root_lin_vel_b = quat_apply_inverse(root_quat_w, root_lin_vel_w)
        root_ang_vel_b = quat_apply_inverse(root_quat_w, root_ang_vel_w)
        return torch.cat([z, projected_gracity, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel], dim=-1)

    def full_to_joint(self, full_state: torch.Tensor):
        _, _, joint_pos, _, _, joint_vel = self.decompose_full_state(full_state)
        return torch.cat([joint_pos, joint_vel], dim=-1)

    def full_to_qpos_qvel(self, full_state: torch.Tensor):
        """
        Decompose to qpos and qvel.
        Note that unlike mujoco convention, the angular velocity in qvel is in world frame instead of body frame
        :return qpos: [root_pos_w, root_quat_w, joint_pos]
        :return qvel: [root_lin_vel_w, root_ang_vel_w, joint_vel]

        """
        return full_state[..., :7+self.num_joints], full_state[..., 7+self.num_joints:]

    def aux_rep_to_full(self, aux_state: torch.Tensor, rep_state: torch.Tensor):
        """
        :param aux_state: [..., aux_state_dim]
        :param rep_state: [..., rep_state_dim]
        :return full_state: [..., full_state_dim]
        """
        root_pos_w, root_quat_w = self.decompose_aux_state(aux_state)
        root_z, project_gravity, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel = self.decompose_rep_state(rep_state)
        root_pos_w[..., -1] = root_z[..., 0]

        root_lin_vel_w = quat_apply(root_quat_w, root_lin_vel_b)
        root_ang_vel_w = quat_apply(root_quat_w, root_ang_vel_b)

        return torch.concat([
            root_pos_w, 
            root_quat_w, 
            joint_pos, 
            root_lin_vel_w, 
            root_ang_vel_w, 
            joint_vel
        ], dim=-1)

    def apply_prediction(self, aux_state, rep_state, prediction):
        """
        :param aux_state: [..., aux_state_dim]
        :param rep_state: [..., rep_state_dim]

        :return next_aux_state: [..., aux_state_dim]
        :return next_rep_state: [..., rep_state_dim]
        """
        _, _, root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel = self.decompose_rep_state(rep_state)
        delta_root_lin_vel_b, delta_root_ang_vel_b, delta_joint_vel = self.decompose_prediction(prediction)
        root_pos_w, root_quat_w = self.decompose_aux_state(aux_state)

        #
        # Update world-frame velocity (using old quaternion)
        #
        next_root_lin_vel_b = root_lin_vel_b + delta_root_lin_vel_b
        next_root_ang_vel_b = root_ang_vel_b + delta_root_ang_vel_b
        next_joint_vel = joint_vel + delta_joint_vel

        next_root_lin_vel_w = quat_apply(root_quat_w, next_root_lin_vel_b)
        next_root_ang_vel_w = quat_apply(root_quat_w, next_root_ang_vel_b)


        #
        # Position update with semi-implicit integrator
        #   x_next - x0 = v0 * dt + a * dt^2 * (m+1)/(2m)
        # where we assume a is constant acceleration, a*dt is predicted delta change in velocity
        #
        next_joint_pos = joint_pos + joint_vel * self.dt + delta_joint_vel * self.C * self.dt
        next_root_pos_w = root_pos_w + quat_apply(
            root_quat_w, root_lin_vel_b + delta_root_lin_vel_b * self.C
        ) * self.dt
        next_root_quat_w = quat_integrate(
            root_quat_w, (root_ang_vel_b + delta_root_ang_vel_b * self.C) * self.dt
        )

        #
        # Update body-frame velocity (using new quaternion)
        # 
        next_root_lin_vel_b = quat_apply_inverse(next_root_quat_w, next_root_lin_vel_w)
        next_root_ang_vel_b = quat_apply_inverse(next_root_quat_w, next_root_ang_vel_w)

        #
        # Assemble next aux_state
        #
        next_aux_state = torch.cat([next_root_pos_w, next_root_quat_w], dim=-1)

        #
        # Assemble next_rep_state
        #
        gravity = torch.zeros_like(root_pos_w)
        gravity[...,-1] = -1.
        next_projected_gravity = quat_apply_inverse(next_root_quat_w, gravity)
        next_rep_state = torch.cat([
            next_root_pos_w[..., 2:3], 
            next_projected_gravity, 
            next_root_lin_vel_b, 
            next_root_ang_vel_b,
            next_joint_pos, 
            next_joint_vel
        ], dim=-1)

        return next_aux_state, next_rep_state




class DynamicsNetwork(nn.Module):
    """
    Dynamcis network ap:[rep_state, action, ctx] -> prediction

    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/models.py#L86
    
    """
    def __init__(
        self, 
        dynamics: GenCoordDynamics,
        action_dim: int,
        sim_ctx_dim: int,
        action_offset, 
        action_scale,
        hidden_dims=[1024, 1024],
        device="cpu"
    ):  
        # TODO: State and action normalization

        super().__init__()
        self.dynamics = dynamics
        self.action_dim = action_dim
        self.sim_ctx_dim = sim_ctx_dim

        self.action_offset = torch.as_tensor(action_offset, dtype=torch.float32, device=device)
        self.action_scale = torch.as_tensor(action_scale, dtype=torch.float32, device=device)
        self.mlp = construct_mlp(
            [self.dynamics.rep_state_dim + action_dim + sim_ctx_dim] + hidden_dims + [dynamics.prediction_dim],
        )

    def forward(
        self, 
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        ctx: torch.Tensor,
        action: torch.Tensor
    ):
        """
        rep_state: [batch, rep_state_dim]
        aux_state: [batch, aux_state_dim]
        ctx: [batch, ctx_dim]
        """
        action = self.action_scale * action + self.action_offset
        x = torch.cat([rep_state, action, ctx], dim=-1)
        prediction = self.mlp(x)
        next_aux_state, next_rep_state = self.dynamics.apply_prediction(aux_state, rep_state, prediction)
        return next_rep_state, next_aux_state



