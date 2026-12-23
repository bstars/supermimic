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
from tasks.motion_tracking.commands import MotionCommandTerm


"""
Proprio Observation
https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L114-L131
"""
def make_proprio_obs_group_cfg() -> ObservationGroupCfg:

    _projected_gravity = ObservationTermCfg(
        func=mdp.projected_gravity, 
        params={"asset_cfg": mdp.SceneEntityCfg(name="robot")}
    )

    _base_ang_vel = ObservationTermCfg(
        func=mdp.base_ang_vel,
        params={"asset_cfg": mdp.SceneEntityCfg(name="robot")},
    )

    _joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": mdp.SceneEntityCfg(
                name="robot",
                joint_names=g1.G1_JOINT_NAMES,
                preserve_order=True
            ),
            "biased": True
        }
    )

    _joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": mdp.SceneEntityCfg(
                name="robot",
                joint_names=g1.G1_JOINT_NAMES,
                preserve_order=True
            ),
        }
    )

    _last_action = ObservationTermCfg(
        func=mdp.last_action,
        params={"action_name": "joint_pos"}
    )

    return ObservationGroupCfg(
        terms={
            "base_ang_vel": _base_ang_vel,
            "projected_gravity": _projected_gravity,
            "joint_pos": _joint_pos,
            "joint_vel": _joint_vel,
            "last_action": _last_action
        },
        concatenate_terms=True,
        concatenate_dim=-1,
        enable_corruption=False
    )



"""
Full State Observation
https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L26-L44

note that joint pos and joint are absolute
"""
def root_pos_w(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.root_link_pos_w - env.scene.env_origins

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
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=g1.G1_JOINT_NAMES, preserve_order=True)   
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
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=g1.G1_JOINT_NAMES, preserve_order=True),   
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
        concatenate_dim=-1,
        enable_corruption=False
    )


"""
Simulation Context Observation
"""

def sim_ctx_feet_friction(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    geom_ids = robot.indexing.geom_ids[asset_cfg.geom_ids]

    # shared_random=True: all selected foot geoms share one coefficient.
    # Component 0 is tangential friction.
    return env.sim.model.geom_friction[:, geom_ids[:1], 0]

def sim_ctx_torso_com(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    body_ids = robot.indexing.body_ids[asset_cfg.body_ids]

    com = env.sim.model.body_ipos[:, body_ids, :] # [num_envs, 1, 3]
    default_com = env.sim.get_default_field("body_ipos")[body_ids]
    return (com - default_com).flatten(start_dim=1)

def sim_ctx_encoder_bias(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    return robot.data.encoder_bias[:, asset_cfg.joint_ids]

def make_sim_ctx_obs_group_cfg() -> ObservationGroupCfg:
    """Raw friction coefficient, torso COM offset (m), and joint encoder bias (rad)."""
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
        params={"asset_cfg": SceneEntityCfg(name="robot", joint_names=g1.G1_JOINT_NAMES, preserve_order=True)}
    )

    return ObservationGroupCfg(
        terms={
            "feet_friction": _feet_friction,
            "torso_com": _torso_com,
            "encoder_bias": _encoder_bias
        },
        concatenate_terms=True,
        concatenate_dim=-1,
        enable_corruption=False,
    )


"""
Motion Command Observation
"""

def motion_motion_idx(env: ManagerBasedRlEnv, command_name: str):
    command: MotionCommandTerm = env.command_manager.get_term(command_name)
    return command._motion_idx[:, None]

def motion_time_step(env: ManagerBasedRlEnv, command_name: str):
    command: MotionCommandTerm = env.command_manager.get_term(command_name)
    return command._time_steps[:, None]

def make_motion_obs_group_cfg() -> ObservationGroupCfg:
    _motion_idx = ObservationTermCfg(
        func=motion_motion_idx,
        params={"command_name": "motion"}
    )

    _time_step = ObservationTermCfg(
        func=motion_time_step,
        params={"command_name": "motion"}
    )

    return ObservationGroupCfg(
        terms={
            "motion_idx": _motion_idx,
            "time_step": _time_step
        },
        concatenate_terms=True,
        concatenate_dim=-1,
        enable_corruption=False,
    )


def make_observations_cfg():
    observations = {
        "proprio": make_proprio_obs_group_cfg(),
        "full_state": make_full_state_obs_group_cfg(),
        "sim_ctx": make_sim_ctx_obs_group_cfg(),
        "motion": make_motion_obs_group_cfg()
    }

    return observations






