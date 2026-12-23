from __future__ import annotations
import os

from scipy.io import loadmat
import numpy as np
import torch
import mujoco
import copy

from dataclasses import dataclass, field
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat, quat_mul, quat_inv, quat_from_euler_xyz, sample_uniform
from mjlab.viewer.debug_visualizer import DebugVisualizer


import g1

"""
env.reset()
 ├─ Reset environment and managers
 │   └─ command._resample_command(env_ids)
 ├─ Forward simulation to refresh derived state
 ├─ command_manager.compute(dt=0, env_ids=env_ids)
 │   ├─ command._update_metrics()
 │   └─ command._update_command(env_ids)
 └─ Compute initial observation

env.step(action)
 ├─ Apply action and physics steps
 ├─ Check terminations
 ├─ Compute reward
 ├─ Apply step/interval events
 ├─ Reset terminated/timed-out environments [if auto-reset enabled]
 │   └─ command._resample_command(reset_env_ids)
 ├─ Forward simulation to refresh derived state
 ├─ command_manager.compute(dt)
 │   ├─ command._update_metrics()
 │   ├─ Decrease resampling timers
 │   ├─ command._resample_command(expired_env_ids) [if any]
 │   └─ command._update_command(None)              [all environments]
 └─ Compute next observation
"""


class MotionCommandTerm(CommandTerm):
    """
    Note that the anchor transform computation is moved to reward/termination computation
    so that we always use the new robot state after physics step
    """
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)

        #
        # Robot
        #
        self.robot: Entity = env.scene[cfg.entity_name]
        anchor_body_id, anchor_body_name = self.robot.find_bodies([g1.G1_ANCHOR_BODY_NAME])
        self.anchor_body_id = anchor_body_id[0]
        self.joint_ids, _ = self.robot.find_joints(g1.G1_JOINT_NAMES, preserve_order=True)

        #
        # Reference Motion Data
        #
        motion_files = [
            os.path.join(g1.LAFAN1_INTERPOLATED_PATH, motion_name + ".mat")
            for motion_name in self.cfg.motions
        ]

        q_hist_all = []
        qdot_hist_all = []
        poses_hist_all = []
        vels_hist_all = []
        num_frames = []

        start_frame = self.cfg.data_start_frame
        end_frame = None if self.cfg.data_num_frames == -1 else start_frame + self.cfg.data_num_frames

        for motion_file in motion_files:
            data = loadmat(motion_file)
            q_hist = torch.tensor(data["q_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)           # [num_frames, 7+29]
            qdot_hist = torch.tensor(data["qdot_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)     # [num_frames, 6+29]
            poses_hist = torch.tensor(data["poses_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)   # [num_frames, num_body, 7]
            vels_hist = torch.tensor(data["vels_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)     # [num_frames, num_body, 6]

            q_hist_all.append(q_hist)
            qdot_hist_all.append(qdot_hist)
            poses_hist_all.append(poses_hist)
            vels_hist_all.append(vels_hist)
            num_frames.append(q_hist.shape[0])

        self._q_hist = torch.cat(q_hist_all, dim=0) # [num_all_frames, 7+29]
        self._qdot_hist = torch.cat(qdot_hist_all, dim=0) # [num_all_frames, 6+29]
        self._poses_hist = torch.cat(poses_hist_all, dim=0) # [num_all_frames, num_body, 7]
        self._vels_hist = torch.cat(vels_hist_all, dim=0) # [num_all_frames, num_body, 6]
        self._num_frames = torch.tensor(num_frames, dtype=torch.long, device=self.device) # [num_motions]
        self._motion_starts = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=self.device),
                self._num_frames.cumsum(dim=0),
            ]
        )[:-1] # [num_motions]
        self.num_motions = len(motion_files)

        # 
        # Commands
        #
        self._resampled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._command = torch.zeros([self.num_envs, (29+29) * self.cfg.num_future_frames], dtype=torch.float32, device=self.device) # (joint_pos + joint_vel) * num_future_frames
        self._motion_idx = torch.zeros([self.num_envs], dtype=torch.long, device=self.device)
        self._time_steps = torch.zeros([self.num_envs], dtype=torch.long, device=self.device) # time step of frame in motion clip
        self._frame_idx = torch.zeros([self.num_envs, self.cfg.num_future_frames], dtype=torch.long, device=self.device) # index in all reference frames.num_future_frames, device=self.device) * self.cfg.num_future_spacing
        self._frame_offsets = torch.arange(self.cfg.num_future_frames, device=self.device) * self.cfg.num_future_spacing
        
        #
        # Debug Visualization
        #
        self.ghost_model: mujoco.MjModel | None = None
        self.ghost_color = np.array([0.5, 0.7, 0.5, 0.5], dtype=np.float32)


    #
    # The following functions should've been @property
    # But we need to use pre-recorded frame_idx in SuperMimic policy training
    # Note that the reference position is about world origin, not env origin
    #

    #
    # Joints
    #
    def ref_joint_pos(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._q_hist[idx, 7:]

    def ref_joint_vel(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._qdot_hist[idx, 6:]

    #
    # Reference Root
    #
    def ref_root_pos_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._q_hist[idx, :3]

    def ref_root_quat_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._q_hist[idx, 3:7]

    def ref_root_lin_vel_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._qdot_hist[idx, :3]

    def ref_root_ang_vel_b(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._qdot_hist[idx, 3:6]


    #
    # Reference Anchor Body
    #
    def ref_anchor_pos_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._poses_hist[idx, 0, :3] 
    def ref_anchor_quat_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._poses_hist[idx, 0, 3:]

    def ref_anchor_lin_vel_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._vels_hist[idx, 0, :3]

    def ref_anchor_ang_vel_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._vels_hist[idx, 0, 3:]

    #
    # Reference Tracked Bodies
    #
    def ref_body_pos_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._poses_hist[idx, :, :3]

    def ref_body_quat_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._poses_hist[idx, :, 3:7]

    def ref_body_lin_vel_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._vels_hist[idx, :, :3]

    def ref_body_ang_vel_w(self, frame_idx=None):
        idx = frame_idx if frame_idx is not None else self._frame_idx
        return self._vels_hist[idx, :, 3:]


    #
    # Core Update
    #
    def get_frame_idx(self, motion_idx: torch.Tensor, time_steps: torch.Tensor, include_future=True):
        """
        :param motion_idx: [batch, ]
        :param time_steps: [batch, ]

        :return 
            if include_future: [batch, num_future_frames]
            else: batch
        """
        current_idx = self._motion_starts[motion_idx] + time_steps
        if include_future: return current_idx[:, None] + self._frame_offsets[None, :]
        else: return current_idx

    @torch.no_grad()
    def compute_command(self, frame_idx):
        """
        :param frame_idx: [batch, ]
        """
        joint_pos = self._q_hist[frame_idx, 7:]       # [batch, num_future_frames, 29]
        joint_vel = self._qdot_hist[frame_idx, 6:]    # [batch, num_future_frames, 29]
        return torch.cat([joint_pos, joint_vel], dim=-1).flatten(start_dim=1)

    @torch.no_grad()
    def _update_command_tensor(self, env_ids):
        env_ids = env_ids if env_ids is not None else slice(None)
        self._command[env_ids] = self.compute_command(self._frame_idx[env_ids])



    @torch.no_grad()
    def _resample_command(self, env_ids):

        if len(env_ids) == 0: return

        #
        # Sample motion clip and frames
        #
        self._motion_idx[env_ids] = torch.randint(low=0, high=self.num_motions, size=(len(env_ids),), device=self.device)
        motion_num_frames = self._num_frames[self._motion_idx[env_ids]]
        num_valid_starts = motion_num_frames - (self.cfg.num_future_frames-1) * self.cfg.num_future_spacing - 1

        if self.cfg.play_start_idx is not None:
            self._time_steps[env_ids] = self.cfg.play_start_idx
        else:
            self._time_steps[env_ids] = (torch.rand(len(env_ids), device=self.device) * num_valid_starts).long()
        self._frame_idx[env_ids] = self.get_frame_idx(self._motion_idx[env_ids], self._time_steps[env_ids])

        #
        # Randomize and reset robot start state
        #
        root_pos_w = self.ref_root_pos_w()[env_ids,0].clone() + self._env.scene.env_origins[env_ids].clone()
        root_quat_w = self.ref_root_quat_w()[env_ids,0].clone()
        root_lin_vel_w = self.ref_root_lin_vel_w()[env_ids,0].clone()
        root_ang_vel_w = quat_apply(root_quat_w, self.ref_root_ang_vel_b()[env_ids,0].clone())

        # randomize root pose
        ranges = [
            self.cfg.root_pose_noise_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(ranges, device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device) # [num_envs, 6]
        root_pos_w += noise[:, :3]
        root_quat_w = quat_mul(quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5]), root_quat_w)

        # randomize root vel
        ranges = [
            self.cfg.root_vel_noise_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(ranges, device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device) # [num_envs, 6]
        root_lin_vel_w += noise[:, :3]
        root_ang_vel_w += noise[:, 3:]

        self.robot.write_root_state_to_sim(
            torch.cat([root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w], dim=-1),
            env_ids=env_ids
        )


        #
        # Randomize and reset joint 
        #
        joint_pos = self.ref_joint_pos()[env_ids,0].clone()
        joint_vel = self.ref_joint_vel()[env_ids,0].clone()
        joint_pos += sample_uniform(
            lower=self.cfg.joint_pos_noise_range[0],
            upper=self.cfg.joint_pos_noise_range[1],
            size=joint_pos.shape,
            device=self.device
        )
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        #
        # Update
        #
        self.robot.clear_state(env_ids=env_ids)
        self._update_command_tensor(env_ids)
        self._resampled[env_ids] = True


    @torch.no_grad()
    def _update_command(self):
        env_ids = (~self._resampled).nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            self._time_steps[env_ids] += 1
            self._frame_idx[env_ids] = self.get_frame_idx(self._motion_idx[env_ids], self._time_steps[env_ids])

        self._update_command_tensor(None)
        self._resampled[:] = False

    def motion_finished(self, motion_idx=None, time_steps=None):
        _time_steps = time_steps if time_steps is not None else self._time_steps
        _motion_idx = motion_idx if motion_idx is not None else self._motion_idx
        return _time_steps + (self.cfg.num_future_frames - 1) * self.cfg.num_future_spacing + 1 >= self._num_frames[_motion_idx]

    @property
    def command(self):
        return self._command

    @property
    def frame_idx(self):
        return self._frame_idx

    def _update_metrics(self): pass

    def _debug_vis_impl(self, visualizer: DebugVisualizer):
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices: return

        if self.ghost_model is None:
            self.ghost_model = copy.deepcopy(self._env.sim.mj_model)
            self.ghost_model.geom_rgba[:] = self.ghost_color

        robot: Entity = self._env.scene[self.cfg.entity_name]
        indexing = robot.indexing
        free_joint_q_adr = indexing.free_joint_q_adr.cpu().numpy()
        joint_q_adr = indexing.joint_q_adr.cpu().numpy()

        for idx in env_indices:
            qpos = np.zeros(self._env.sim.mj_model.nq)
            qpos[free_joint_q_adr[0:3]] = (self.ref_root_pos_w()[idx,0] + self._env.scene.env_origins[idx]).cpu().numpy()
            qpos[free_joint_q_adr[3:7]] = self.ref_root_quat_w()[idx,0].cpu().numpy()
            qpos[joint_q_adr] = self.ref_joint_pos()[idx,0].cpu().numpy()
            visualizer.add_ghost_mesh(qpos, model=self.ghost_model, label="ghost_%d" % idx)

@dataclass
class MotionCommandCfg(CommandTermCfg):
    entity_name: str
    motions: list[str]

    # 
    # If num_future_frames=3, num_future_spacing=5,
    # then the command contain reference frames in t, t+5, t+10
    #
    num_future_frames: int
    num_future_spacing: int

    data_start_frame: int
    data_num_frames: int

    play_start_idx: int | None

    root_pose_noise_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    root_vel_noise_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_pos_noise_range: tuple[float, float] = (0., 0.)


    def build(self, env: ManagerBasedRlEnv) -> MotionCommandTerm:
        return MotionCommandTerm(self, env)


def make_commands_cfg(
    motions, 
    num_future_frames=5, 
    num_future_spacing=5,
    data_start_frame=0,
    data_num_frames=-1,
    play_start_idx=0, 
    noise_start=False,
    debug_vis=False):

    if noise_start:
        root_pose_noise_range = {
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.0, 0.0),
            "roll": (-np.pi/18, np.pi/18),
            "pitch": (-np.pi/18, np.pi/18),
            "yaw": (-np.pi/18, np.pi/18)
        }

        root_vel_noise_range = {
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.0, 0.0),
            "roll": (-np.pi/18, np.pi/18),
            "pitch": (-np.pi/18, np.pi/18),
            "yaw": (-np.pi/18, np.pi/18)
        }

        joint_pos_noise_range = (-np.pi/12, np.pi/12)
        motion: MotionCommandCfg = MotionCommandCfg(
            entity_name="robot",
            motions=motions,
            num_future_frames=num_future_frames,
            num_future_spacing=num_future_spacing,
            data_start_frame=data_start_frame,
            data_num_frames=data_num_frames,
            play_start_idx=play_start_idx,
            root_pose_noise_range=root_pose_noise_range,
            root_vel_noise_range=root_vel_noise_range,
            joint_pos_noise_range=joint_pos_noise_range,

            resampling_time_range=(1.0e9, 1.0e9),
            debug_vis=debug_vis
        )
    else:
        motion: MotionCommandCfg = MotionCommandCfg(
            entity_name="robot",
            motions=motions,
            num_future_frames=num_future_frames,
            num_future_spacing=num_future_spacing,
            data_start_frame=data_start_frame,
            data_num_frames=data_num_frames,
            play_start_idx=play_start_idx,

            resampling_time_range=(1.0e9, 1.0e9),
            debug_vis=debug_vis
        )


    return { "motion": motion }