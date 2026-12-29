from __future__ import annotations
import os

from scipy.io import loadmat
import numpy as np
import torch
import mujoco
import copy
from typing import Literal

from dataclasses import dataclass, field
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat, quat_mul, quat_inv, quat_from_euler_xyz, sample_uniform
from mjlab.viewer.debug_visualizer import DebugVisualizer


import g1
import utils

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
        # Constants
        #
        self.goal_dim = self.cfg.num_future_frames * (3+6+29+29)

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
        self._motion = torch.zeros([self.num_envs, 2], dtype=torch.long, device=self.device) # first column is motion idx, second column is time step in that motion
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
    def ref_joint_pos(self, frame_idx):
        return self._q_hist[frame_idx, 7:]

    def ref_joint_vel(self, frame_idx):
        return self._qdot_hist[frame_idx, 6:]

    #
    # Reference Root
    #
    def ref_root_pos_w(self, frame_idx):
        return self._q_hist[frame_idx, :3]

    def ref_root_quat_w(self, frame_idx):
        return self._q_hist[frame_idx, 3:7]

    def ref_root_lin_vel_w(self, frame_idx):
        return self._qdot_hist[frame_idx, :3]

    def ref_root_ang_vel_b(self, frame_idx):
        return self._qdot_hist[frame_idx, 3:6]


    #
    # Reference Anchor Body
    #
    def ref_anchor_pos_w(self, frame_idx):
        return self._poses_hist[frame_idx, 0, :3] 
    
    def ref_anchor_quat_w(self, frame_idx):
        return self._poses_hist[frame_idx, 0, 3:]

    def ref_anchor_lin_vel_w(self, frame_idx):
        return self._vels_hist[frame_idx, 0, :3]

    def ref_anchor_ang_vel_w(self, frame_idx):
        return self._vels_hist[frame_idx, 0, 3:]

    #
    # Reference Tracked Bodies
    #
    def ref_body_pos_w(self, frame_idx):
        return self._poses_hist[frame_idx, :, :3]

    def ref_body_quat_w(self, frame_idx):
        return self._poses_hist[frame_idx, :, 3:7]

    def ref_body_lin_vel_w(self, frame_idx):
        return self._vels_hist[frame_idx, :, :3]

    def ref_body_ang_vel_w(self, frame_idx):
        return self._vels_hist[frame_idx, :, 3:]


    #
    # Core Update
    #
    def get_frame_idx(self, motion: torch.Tensor=None, include_future=True):
        """
        :param motion: [batch, 2]
        :return 
            if include_future: [batch, num_future_frames]
            else: batch
        """
        _motion = motion if motion is not None else self._motion
        current_idx = self._motion_starts[_motion[:,0]] + _motion[:,1]
        if include_future: return current_idx[:, None] + self._frame_offsets[None, :]
        else: return current_idx

    @torch.no_grad()
    def compute_command(self, frame_idx):
        """
        :param frame_idx: [batch, num_future_frames]
        """
        joint_pos = self._q_hist[frame_idx, 7:]       # [batch, num_future_frames, 29]
        joint_vel = self._qdot_hist[frame_idx, 6:]    # [batch, num_future_frames, 29]
        return torch.cat([joint_pos, joint_vel], dim=-1)

    def compute_goal(self, motion: torch.Tensor, rob_root_pos_w: torch.Tensor, rob_root_quat_w: torch.Tensor, rel_pos:Literal["reference", "robot"] = "reference"):
        """
        Compute the goal input to the policy based on reference motion and robot root pose.

        :param motion: [batch, 2]
            motion[:, 0] is the motion clip index
            motion[:, 1] is the timestep within the motion clip
        :param rob_root_pos_w: [batch, 3]
        :param rob_root_quat_w: [batch, 4]
        :param rel_pos: Origin used to compute relative position.
            1. "reference": use the first reference position in the current goal window.
            2. "robot": use the current robot root position.

        Both relative position and relative orientation are expressed in robot frame
        

        In the official implementation
            relative rotation is always expressed in robot frame
            relative position is expressed in reference frame in "proprio" mode
            relative position is expressed in robot frame in "robot" mode
        But they assume knowing robot rotation anyway,

        https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L346
        https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L194-L204

        :return: [batch, num_future_frames * (3+6+29+29)]
        """
        
        frame_idx = self.get_frame_idx(motion, include_future=True) # [batch, num_future_frames]
        ref_root_pos_w = self.ref_root_pos_w(frame_idx) # [batch, num_future_frames, 3]
        ref_root_quat_w = self.ref_root_quat_w(frame_idx) # [batch, num_future_frames, 4]

        if rel_pos == "reference":
            origin_pos = ref_root_pos_w[:, :1, :] # [batch, 1, 3]
        elif rel_pos == "robot":
            origin_pos = rob_root_pos_w[:, None, :] # [batch, 1, 3]
        else:
            raise ValueError(f"Unknown rel_pos: {rel_pos}")
        
        rel_pose = utils.relative_pose(
            ref_root_pos_w, 
            ref_root_quat_w, 
            origin_pos,
            rob_root_quat_w[:, None, :].expand_as(ref_root_quat_w) # [batch, num_future_frames, 4]
        ) # [batch, num_future_frames, 9]
        ref_motion = self.compute_command(frame_idx) # [batch, num_future_frames, 29+29]

        goal = torch.cat([rel_pose, ref_motion], dim=-1).flatten(start_dim=1)
        return goal




    @torch.no_grad()
    def _resample_command(self, env_ids):

        if len(env_ids) == 0: return

        #
        # Sample motion clip and frames
        #
        self._motion[env_ids, 0] = torch.randint(low=0, high=self.num_motions, size=(len(env_ids),), device=self.device)
        motion_num_frames = self._num_frames[self._motion[env_ids, 0]]
        num_valid_starts = motion_num_frames - (self.cfg.num_future_frames-1) * self.cfg.num_future_spacing - 1

        if self.cfg.play_start_idx is not None:
            self._motion[env_ids, 1] = self.cfg.play_start_idx
        else:
            self._motion[env_ids, 1] = (torch.rand(len(env_ids), device=self.device) * num_valid_starts).long()

        frame_idx = self.get_frame_idx(self._motion[env_ids], include_future=False)

        #
        # Randomize and reset robot start state
        #
        root_pos_w = self.ref_root_pos_w(frame_idx) + self._env.scene.env_origins[env_ids]
        root_quat_w = self.ref_root_quat_w(frame_idx).clone()
        root_lin_vel_w = self.ref_root_lin_vel_w(frame_idx).clone()
        root_ang_vel_w = quat_apply(root_quat_w, self.ref_root_ang_vel_b(frame_idx))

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
        joint_pos = self.ref_joint_pos(frame_idx).clone()
        joint_vel = self.ref_joint_vel(frame_idx).clone()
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
        self._resampled[env_ids] = True


    @torch.no_grad()
    def _update_command(self):
        env_ids = (~self._resampled).nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            self._motion[env_ids, 1] += 1

        self._resampled[:] = False

    def motion_finished(self, motion=None):
        _motion = motion if motion is not None else self._motion
        _time_steps = _motion[:,1]
        _motion_idx = _motion[:,0]
        return _time_steps + (self.cfg.num_future_frames - 1) * self.cfg.num_future_spacing + 1 >= self._num_frames[_motion_idx]

    @property
    def command(self):
        return self._motion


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

        frame_idx = self.get_frame_idx(include_future=False)

        for idx in env_indices:
            f = frame_idx[idx]
            qpos = np.zeros(self._env.sim.mj_model.nq)

            qpos[free_joint_q_adr[0:3]] = (
                self.ref_root_pos_w(f) + self._env.scene.env_origins[idx]
            ).cpu().numpy()

            qpos[free_joint_q_adr[3:7]] = self.ref_root_quat_w(f).cpu().numpy()
            qpos[joint_q_adr] = self.ref_joint_pos(f).cpu().numpy()

            visualizer.add_ghost_mesh(
                qpos, model=self.ghost_model, label="ghost_%d" % idx
            )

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