import torch
import mjlab.envs.mdp as mdp
from mjlab.envs.mdp import SceneEntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.entity import Entity
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, quat_apply_inverse, matrix_from_quat

import sys
sys.path.append("../..")
import g1
from tasks.motion_tracking.commands import MotionCommand




"""
Full State Observation
https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L26-L44

note that joint pos and joint are absolute
"""
def root_pos_w(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_pos_w # NOTE: Supermimic subtracts env origins

def root_quat_w(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_quat_w


def joint_pos(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.joint_pos[:, asset_cfg.joint_ids]

def joint_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids]

def root_lin_vel_w(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_lin_vel_w

def root_ang_vel_w(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Root link angular velocity in world coordinates."""
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_ang_vel_w


def make_full_state_obs_group_cfg() -> ObservationGroupCfg:
    """
    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L171
    """
    _root_pos_w = ObservationTermCfg(
        func=root_pos_w,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
    )

    _root_quat_w = ObservationTermCfg(
        func=root_quat_w,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
    )

    _joint_pos = ObservationTermCfg(
        func=joint_pos,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=g1.G1_MJ_JOINT_NAMES, preserve_order=True)   
        }
    )

    _root_lin_vel_w = ObservationTermCfg(
        func=root_lin_vel_w,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
    )

    _root_ang_vel_w = ObservationTermCfg(
        func=root_ang_vel_w,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
    )

    _joint_vel = ObservationTermCfg(
        func=joint_vel,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=g1.G1_MJ_JOINT_NAMES, preserve_order=True),   
        }
    )

    return ObservationGroupCfg(
        terms={
            "root_pos_w": _root_pos_w,
            "root_quat_w": _root_quat_w,
            "joint_pos": _joint_pos,
            "root_lin_vel_w": _root_lin_vel_w,
            "root_ang_vel_w": _root_ang_vel_w,
            "joint_vel": _joint_vel
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


"""
Simulation Context Observation
"""

def _normalize_sim_ctx(values: torch.Tensor, ranges,
) -> torch.Tensor:
    """Map configured randomization ranges to [-1, 1]."""
    bounds = values.new_tensor(ranges)
    low, high = bounds.unbind(dim=-1)
    mean = (low + high) / 2
    half_width = (high - low) / 2
    scale = torch.where(
        half_width > 1e-3,
        half_width,
        torch.ones_like(half_width),
    )
    return (values - mean) / scale

def sim_ctx_feet_friction(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    geom_ids = robot.indexing.geom_ids[asset_cfg.geom_ids]

    # shared_random=True: all selected foot geoms share one coefficient.
    # Component 0 is tangential friction.
    friction = env.sim.model.geom_friction[:, geom_ids[:1], 0]
    ranges = env.cfg.events["feet_friction"].params["ranges"]
    return _normalize_sim_ctx(friction, ranges)

def sim_ctx_torso_com(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    body_ids = robot.indexing.body_ids[asset_cfg.body_ids]

    com = env.sim.model.body_ipos[:, body_ids, :] # [num_envs, 1, 3]
    default_com = env.sim.get_default_field("body_ipos")[body_ids]
    offset = (com - default_com).flatten(start_dim=1)
    ranges = env.cfg.events["torso_com"].params["ranges"]
    return _normalize_sim_ctx(offset, [ranges[i] for i in range(3)])

def sim_ctx_encoder_bias(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    bias = robot.data.encoder_bias[:, asset_cfg.joint_ids]
    ranges = env.cfg.events["encoder_bias"].params["bias_range"]
    return _normalize_sim_ctx(bias, ranges)

def make_sim_ctx_obs_group_cfg() -> ObservationGroupCfg:
    _feet_friction = ObservationTermCfg(
        func=sim_ctx_feet_friction,
        params={"asset_cfg": SceneEntityCfg(name="robot", geom_names=r"^(left|right)_foot[1-7]_collision$")}
    )

    _torso_com = ObservationTermCfg(
        func=sim_ctx_torso_com,
        params={"asset_cfg": SceneEntityCfg(name="robot", body_names=("torso_link",))}
    )

    _encoder_bias = ObservationTermCfg(
        func=sim_ctx_encoder_bias,
        params={"asset_cfg": SceneEntityCfg(name="robot")}
    )

    return ObservationGroupCfg(
        terms={
            "feet_friction": _feet_friction,
            "torso_com": _torso_com,
            "encoder_bias": _encoder_bias
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


"""
Motion Command Observation
"""

def motion_frame_idx(env: ManagerBasedRlEnv, command_name: str):
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.frame_idx[:, None]

def make_frame_idx_obs_group_cfg() -> ObservationGroupCfg:
    _frame_idx = ObservationTermCfg(
        func=motion_frame_idx,
        params={"command_name": "motion"}
    )

    return ObservationGroupCfg(
        terms={
            "frame_idx": _frame_idx,
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def make_observations_cfg():
    observations = {
        "full_state": make_full_state_obs_group_cfg(),
        "sim_ctx": make_sim_ctx_obs_group_cfg(),
        "frame_idx": make_frame_idx_obs_group_cfg()
    }

    return observations






