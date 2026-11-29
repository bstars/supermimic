from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


def make_events_cfg() -> dict[str, EventTermCfg]:
    base_com = EventTermCfg(
        func=dr.body_com_offset,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=("torso_link",),
            ),
            "operation": "add",
            "ranges": {
                0: (-0.025, 0.025),  # x, meters
                1: (-0.05, 0.05),    # y, meters
                2: (-0.05, 0.05),    # z, meters
            },
        },
    )

    encoder_bias = EventTermCfg(
        func=dr.encoder_bias,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "bias_range": (-0.01, 0.01),  # radians
        },
    )

    foot_friction = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                geom_names=r"^(left|right)_foot[1-7]_collision$",
            ),
            "operation": "abs",
            "ranges": (0.3, 1.2),
            "shared_random": True,
        },
    )

    return {
        "base_com": base_com,
        "encoder_bias": encoder_bias,
        "foot_friction": foot_friction,
    }