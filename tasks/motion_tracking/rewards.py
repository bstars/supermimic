import time
import torch
from torch import nn
import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg, ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_inv, quat_conjugate, quat_mul, axis_angle_from_quat, yaw_quat, quat_apply
from mjlab.entity import Entity
from mjlab.envs.mdp import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.managers.reward_manager import RewardTermCfg


from tasks.motion_tracking.commands import MotionCommandTerm
import g1


def compute_tracking_reward(
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
    rob_body_pos_w: torch.Tensor,
    rob_body_quat_w: torch.Tensor,
    rob_body_lin_vel_w: torch.Tensor,
    rob_body_ang_vel_w: torch.Tensor
):  
    """
    Differentiable motion tracking reward

    :param ref_body_pos_w / rob_body_pos_w: [..., num_tracked_bodies, 3]
    :param ref_body_quat_w / rob_body_quat_w: [..., num_tracked_bodies, 4]
    :param ref_body_lin_vel_w / rob_body_lin_vel_w: [..., num_tracked_bodies, 3]
    :param ref_body_ang_vel_w / rob_body_ang_vel_w: [..., num_tracked_bodies, 3]

    for each or parameter x, x[..., 0, :] is the anchor body
    :return tracking_reward: [...,]
    """
    tracking_rewards = torch.zeros(*ref_body_pos_w.shape[:-2], dtype=torch.float32, device=ref_body_pos_w.device)

    #
    # Anchor body position
    #
    anchor_pos_diff = torch.sum(
        (ref_body_pos_w[..., 0, :] - rob_body_pos_w[..., 0, :]) ** 2,
        dim=-1
    )
    tracking_rewards += 0.5 * torch.exp( - anchor_pos_diff / (0.3**2))

    #
    # Anchor orientation
    #
    quat = quat_mul(
        quat_inv(rob_body_quat_w[..., 0, :]), ref_body_quat_w[..., 0, :]
    ) # [..., 4]
    angle = 2 * torch.atan2(
        torch.linalg.vector_norm(quat[..., 1:], dim=-1),
        quat[..., 0].abs()
    ) # [..., ]
    anchor_ori_diff = angle.square()
    tracking_rewards += 0.5 * torch.exp(-anchor_ori_diff / (0.4**2))


    #
    # Anchor transform: compute target body pose and velocity
    #
    target_anchor_pos_w = torch.cat([
        rob_body_pos_w[..., 0, :2],
        ref_body_pos_w[..., 0, 2:3],
    ], dim=-1)

    delta_quat_w = yaw_quat(
        quat_mul(
            rob_body_quat_w[..., 0, :],
            quat_inv(ref_body_quat_w[..., 0, :])
        )
    ) # [..., 4]
    delta_quat_w = delta_quat_w[..., None, :].expand_as(ref_body_quat_w) # [..., num_tracked_bodies, 4]

    target_body_pos_w = target_anchor_pos_w[..., None, :] \
        + quat_apply(delta_quat_w, ref_body_pos_w - ref_body_pos_w[..., :1, :])
    target_body_quat_w = quat_mul(delta_quat_w, ref_body_quat_w) #  [..., num_tracked_bodies, 4]
    target_body_lin_vel_w = quat_apply(delta_quat_w, ref_body_lin_vel_w) # [..., num_tracked_bodies, 3]
    target_body_ang_vel_w = quat_apply(delta_quat_w, ref_body_ang_vel_w) # [..., num_tracked_bodies, 3]

    #
    # Body position
    #
    body_pos_diff = torch.mean(
        torch.sum(
            (target_body_pos_w - rob_body_pos_w)**2, dim=-1
        ),
        dim=-1
    ) #[...,]
    tracking_rewards += torch.exp(-body_pos_diff / (0.3**2))

    #
    # Body orientation
    #
    quat = quat_mul(quat_inv(rob_body_quat_w), target_body_quat_w) # [..., num_tracked_bodies, 4]
    angle = 2 * torch.atan2(
        torch.linalg.vector_norm(quat[..., 1:], dim=-1),
        quat[..., 0].abs()
    ) # [..., num_tracked_bodies]
    body_ori_diff = torch.mean(angle.square(), dim=-1) # [...,]
    tracking_rewards += torch.exp(-body_ori_diff / (0.4**2))

    #
    # Body linear velocity
    #
    body_lin_vel_diff = torch.mean(
        torch.sum(
            (rob_body_lin_vel_w - target_body_lin_vel_w) ** 2, dim=-1
        ),
        dim=-1
    )
    tracking_rewards += torch.exp(-body_lin_vel_diff / 1.)

    # 
    # Body angular velocity
    #
    body_ang_vel_diff = torch.mean(
        torch.sum(
            (rob_body_ang_vel_w - target_body_ang_vel_w) ** 2, dim=-1
        ),
        dim=-1
    )
    tracking_rewards += torch.exp(-body_ang_vel_diff / (3.14 ** 2))

    return tracking_rewards


"""
MJLab reward
"""
def tracking_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    command: MotionCommandTerm = env.command_manager.get_term("motion")
    frame_idx = command.get_frame_idx(include_future=False)

    return compute_tracking_reward(
        ref_body_pos_w=command.ref_body_pos_w(frame_idx),
        ref_body_quat_w=command.ref_body_quat_w(frame_idx),
        ref_body_lin_vel_w=command.ref_body_lin_vel_w(frame_idx),
        ref_body_ang_vel_w=command.ref_body_ang_vel_w(frame_idx),
        rob_body_pos_w=robot.data.body_link_pos_w[:, asset_cfg.body_ids, :] - env.scene.env_origins[:, None, :],
        rob_body_quat_w=robot.data.body_link_quat_w[:, asset_cfg.body_ids, :],
        rob_body_lin_vel_w=robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :],
        rob_body_ang_vel_w=robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    )



def make_rewards_cfg():
    _tracking = RewardTermCfg(
        func=tracking_reward,
        weight=1.,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", body_names=g1.G1_TRACKED_BODY_NAMES, preserve_order=True)
        }
    )

    #
    # Action smoothness
    #
    _action_rate_l2 = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.1,
    )

    #
    # Soft joint position limits
    #
    _joint_limit = RewardTermCfg(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=(".*",),
            )
        }
    )

    return {
        "tracking": _tracking,
        "action_rate_l2": _action_rate_l2,
        "joint_limit": _joint_limit,
    }