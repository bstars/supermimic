from mjlab.managers.event_manager import EventTermCfg
from mjlab.envs.mdp import dr, SceneEntityCfg
from mjlab.envs import mdp

import g1

from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

"""
https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L187-L191
https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/tracking_env_cfg.py#L172-L202
"""

def make_events_cfg() -> dict[str, EventTermCfg]:
    """
    Domain randomization / Simulation context
    https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/tasks/env_cfgs.py#L187-L191
    https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/tracking_env_cfg.py#L172-L202
    https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/config/g1/env_cfgs.py#L59
    """

    _torso_com = EventTermCfg(
        mode="startup",
        func=dr.body_com_offset,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", body_names=("torso_link",)),
            "operation": "add",
            "ranges": {
                0: (-0.025, 0.025),
                1: (-0.05, 0.05),
                2: (-0.05, 0.05),
            }
        }
    )

    _feet_friction = EventTermCfg(
        mode="startup",
        func=dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", geom_names=r"^(left|right)_foot[1-7]_collision$"),
            "operation": "abs",
            "ranges": (0.3, 1.2),
            "shared_random": True, 
        }
    )

    _encoder_bias = EventTermCfg(
        mode="startup",
        func=dr.encoder_bias,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=g1.G1_MJ_JOINT_NAMES),
            "bias_range": (-0.01, 0.01)
        }
    )

    return {
        "torso_com": _torso_com,
        "feet_friction": _feet_friction,
        "encoder_bias": _encoder_bias
    }