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
from env.commands import MotionCommand


#
# ProprioObsGroup
# Table A.1 in SuperMimic paper
#
def make_proprio_obs_group_cfg(enable_corruption=False) -> dict[str, ObservationTermCfg]:

    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={
            "asset_cfg": mdp.SceneEntityCfg(name="robot", joint_names=g1.G1_MJ_JOINT_NAMES, preserve_order=True),
            "biased": enable_corruption,
        },
        noise=Unoise(-0.01, 0.01)
    )

    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": mdp.SceneEntityCfg(name="robot", joint_names=g1.G1_MJ_JOINT_NAMES, preserve_order=True)
        },
        noise=Unoise(-0.5, 0.5)
    )

    base_ang_vel = ObservationTermCfg(
        func=mdp.base_ang_vel,
        params={"asset_cfg": mdp.SceneEntityCfg(name="robot")},
        noise=Unoise(n_min=-0.2, n_max=0.2)
    )

    projected_gravity = ObservationTermCfg(
        func=mdp.projected_gravity,
        params={"asset_cfg": mdp.SceneEntityCfg(name="robot")},
        noise=Unoise(n_min=-0.05, n_max=0.05)
    )

    last_action = ObservationTermCfg(
        func=mdp.last_action,
        params={"action_name": "joint_pos"}
    )

    return ObservationGroupCfg(
        terms={
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "last_action": last_action,
            "base_ang_vel": base_ang_vel,
            "projected_gravity": projected_gravity,
        },
        concatenate_terms=True,
        concatenate_dim=-1,
        enable_corruption=enable_corruption
    )



#
# CommandObsGroup
#
def make_command_obs_group_cfg() -> dict[str, ObservationTermCfg]:
    motion = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "motion"}
    )
    return ObservationGroupCfg(
        terms={"motion" : motion},
        concatenate_terms=True,
        concatenate_dim=-1,
        enable_corruption=False
    )


def make_observations_cfg():
    observtions = {
        "proprio_noise": make_proprio_obs_group_cfg(enable_corruption=True),
        "proprio_clean": make_proprio_obs_group_cfg(enable_corruption=False),
        "command": make_command_obs_group_cfg()
    }
    return observtions