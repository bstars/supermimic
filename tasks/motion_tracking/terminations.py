import torch
import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import SceneEntityCfg
from mjlab.entity import Entity
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse


import g1
from tasks.motion_tracking.commands import MotionCommandTerm

def bad_anchor_z(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg, threshold: float):
    command: MotionCommandTerm = env.command_manager.get_term(command_name)
    robot: Entity = env.scene[asset_cfg.name]

    frame_idx = command.get_frame_idx(include_future=False)

    return torch.abs(
        command.ref_anchor_pos_w(frame_idx)[:, -1] - robot.data.body_link_pos_w[:, asset_cfg.body_ids[0], -1]
    ) > threshold

def bad_anchor_ori(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg, threshold: float):
    command: MotionCommandTerm = env.command_manager.get_term(command_name)
    robot: Entity = env.scene[asset_cfg.name]

    frame_idx = command.get_frame_idx(include_future=False)

    ref_gravity = quat_apply_inverse(
        command.ref_anchor_quat_w(frame_idx),
        robot.data.gravity_vec_w
    )
    rob_gravity = quat_apply_inverse(
        robot.data.body_link_quat_w[:, asset_cfg.body_ids[0], :],
        robot.data.gravity_vec_w
    )

    return (ref_gravity[:, 2] - rob_gravity[:, 2]).abs() > threshold


def motion_finished(env: ManagerBasedRlEnv, command_name: str):
    command: MotionCommandTerm = env.command_manager.get_term(command_name)
    return command.motion_finished()


#
# TerminationCfg
# 
# SuperMimic does not consider end-effector
# https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/tasks/env_cfgs.py#L178
#
def make_termination_cfg():

    bad_anchor_z_ = TerminationTermCfg(
        func=bad_anchor_z,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(name="robot", body_names=[g1.G1_ANCHOR_BODY_NAME]),
            "threshold": 0.25
        }
    )

    bad_anchor_ori_ = TerminationTermCfg(
        func=bad_anchor_ori,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(name="robot", body_names=[g1.G1_ANCHOR_BODY_NAME]),
            "threshold": 0.8
        }
    )

    motion_finished_ = TerminationTermCfg(
        func=motion_finished,
        params={"command_name": "motion"},
        time_out=True
    )


    time_out_ = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True
    )

    return {
        "bad_anchor_z": bad_anchor_z_,
        "bad_anchor_ori": bad_anchor_ori_,
        "motion_finished": motion_finished_,
        "time_out": time_out_
    }