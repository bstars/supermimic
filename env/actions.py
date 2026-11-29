from mjlab.managers.action_manager import ActionTermCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.asset_zoo.robots import G1_ACTION_SCALE


#
# Termination criterion in SuperMimic Paper
# Appendix A, Action
#

def make_actions_cfg() -> dict[str, ActionTermCfg]:
    joint_pos = JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=dict(G1_ACTION_SCALE),
        use_default_offset=True,
    )

    return { "joint_pos": joint_pos }