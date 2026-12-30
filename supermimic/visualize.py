import time
import torch
from torch import nn
from mjlab.viewer import ViserPlayViewer
from mjlab.envs import ManagerBasedRlEnvCfg, ManagerBasedRlEnv
from tensordict import TensorDict
from mjlab.utils.lab_api.math import quat_inv, quat_conjugate, quat_mul, axis_angle_from_quat, yaw_quat, quat_apply



from supermimic.trainer import SuperMimic
from tasks.motion_tracking.commands import MotionCommandTerm
from tasks.motion_tracking.env import make_env_cfg



if __name__ == '__main__':

    motions = [
        # "walk1_subject2",
        "dance1_subject2",
        # "fight1_subject2",
    ]
    env_cfg = make_env_cfg(
        num_envs=4,
        env_spacing=2.0,
        motions=motions,
        num_future_frames=10,
        num_future_spacing=5,
        data_num_frames=5000,
        play_start_idx=0,
        debug_vis=True
    )
    env_cfg.events.clear()
    env_cfg.episode_length_s = 1_000_000
    supermimic = SuperMimic(env_cfg, device="cuda:0")
    supermimic.load("./mimic.pth")

    supermimic.motion_encoder.eval()
    supermimic.policy.eval()
    
    supermimic.collect_data(1_000_000)