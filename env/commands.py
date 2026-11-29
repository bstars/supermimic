from __future__ import annotations
import os


from scipy.io import loadmat
import numpy as np
import torch
import mujoco
import copy

from dataclasses import dataclass
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.entity import Entity

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat, quat_mul, quat_inv
from mjlab.viewer.debug_visualizer import DebugVisualizer


import g1


#
# The command term contains
# (
#   reference anchor position
#   reference anchor orientation
#   reference joint position
#   reference joint velocity
# )
# all up to future few frames
#
# Note that command term is not directly used goal. 
# The goal is later computed from state and command by 
#   compute_goal(state, command)
#


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg:MotionCommandCfg, env:ManagerBasedRlEnv):
        super().__init__(cfg, env)

        #
        # Robot
        #
        self.robot : Entity = env.scene[cfg.entity_name]
        anchor_body_ids, anchor_body_names = self.robot.find_bodies([g1.G1_ANCHOR_BODY_NAME])
        self.anchor_body_id = anchor_body_ids[0]
        self.joint_ids, _ = self.robot.find_joints(g1.G1_MJ_JOINT_NAMES, preserve_order=True)

        #
        # Motion
        #
        motion_files = [
            os.path.join(g1.LAFAN1_INTERPOLATED_PATH, motion_name + ".mat")
            for motion_name in self.cfg.motions
        ]

        q_hist_all = []
        qdot_hist_all = []
        poses_hist_all = []
        vels_hist_all = []
        motion_lengths = []

        start_frame = self.cfg.start_frame
        end_frame = None if self.cfg.num_frames == -1 else start_frame + self.cfg.num_frames

        for motion_file in motion_files:
            data = loadmat(motion_file)
            q_hist = torch.tensor(data["q_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)    # [num_frame, 7+29]
            qdot_hist = torch.tensor(data["qdot_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)   # [num_frame, 6+29]
            poses_hist = torch.tensor(data["poses_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device) # [num_frame, num_body, 7]
            vels_hist = torch.tensor(data["vels_hist"][start_frame:end_frame], dtype=torch.float32, device=self.device)   # [num_frame, num_body, 6]

            q_hist_all.append(q_hist)
            qdot_hist_all.append(qdot_hist)
            poses_hist_all.append(poses_hist)
            vels_hist_all.append(vels_hist)
            motion_lengths.append(q_hist.shape[0])

        self.q_hist = torch.cat(q_hist_all, dim=0)
        self.qdot_hist = torch.cat(qdot_hist_all, dim=0)
        self.poses_hist = torch.cat(poses_hist_all, dim=0)
        self.vels_hist = torch.cat(vels_hist_all, dim=0)
        self.num_frames = torch.tensor(motion_lengths, dtype=torch.long, device=self.device)
        self.motion_starts = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=self.device),
                self.num_frames.cumsum(dim=0),
            ]
        )[:-1]
        self.num_motions = len(motion_files)

        #
        # Commands
        #
        self._resampled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._command = torch.zeros([self.num_envs, self.cfg.num_future_frames, (3+4+29+29) ], dtype=torch.float32, device=self.device) # (root pos + root quat + joint_pos + joint_vel)
        self._motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._frame_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # 
        # Debug Visualization
        #
        self.ghost_model: mujoco.MjModel | None = None
        self.ghost_color = np.array([0.5, 0.7, 0.5, 0.5], dtype=np.float32)

    
    # 
    # Reference joint in immediate frame
    #
    @property # [num_env, 29]
    def ref_joint_pos(self):    return self.q_hist[self._frame_ids, 7:]

    @property
    def ref_joint_vel(self):    return self.qdot_hist[self._frame_ids, 6:]

    #
    # Reference root in immediate frame
    #
    @property  # [num_envs, 3]
    def ref_root_pos_w(self):   return self.q_hist[self._frame_ids, :3] + self._env.scene.env_origins

    @property  # [num_envs, 4]
    def ref_root_quat_w(self):  return self.q_hist[self._frame_ids, 3:7]

    @property  # [num_envs, 3]
    def ref_root_lin_vel_w(self):   return self.qdot_hist[self._frame_ids, :3]

    @property  # [num_envs, 3]
    def ref_root_ang_vel_b(self):   return self.qdot_hist[self._frame_ids, 3:6]

    #
    # Reference tracked bodies in immediate frame
    #
    @property  # [num_envs, num_body, 3]
    def ref_body_pos_w(self):   return self.poses_hist[self._frame_ids, :, :3] + self._env.scene.env_origins[:, None, :]

    @property  # [num_envs, num_body, 4]
    def ref_body_quat_w(self):  return self.poses_hist[self._frame_ids, :, 3:7]

    @property  # [num_envs, num_body, 3]
    def ref_body_lin_vel_w(self):   return self.vels_hist[self._frame_ids, :, :3]

    @property  # [num_envs, num_body, 3]
    def ref_body_ang_vel_w(self):   return self.vels_hist[self._frame_ids, :, 3:]

    #
    # Reference anchor body in immediate frame
    #
    @property  # [num_envs, 3]
    def ref_anchor_pos_w(self): return self.poses_hist[self._frame_ids, 0, :3] + self._env.scene.env_origins

    @property  # [num_envs, 4]
    def ref_anchor_quat_w(self):    return self.poses_hist[self._frame_ids, 0, 3:]

    @property  # [num_envs, 3]
    def ref_anchor_lin_vel_w(self): return self.vels_hist[self._frame_ids, 0, :3]

    @property  # [num_envs, 3]
    def ref_anchor_ang_vel_w(self): return self.vels_hist[self._frame_ids, 0, 3:]

    def get_frame_ids(self, motion_ids, time_steps):
        return self.motion_starts[motion_ids] + time_steps

    #
    # Core Updates
    #
    @torch.no_grad()
    def _update_command_tensor(self, env_ids):
        env_ids = env_ids if env_ids is not None else slice(None)
        frame_offsets = torch.arange(self.cfg.num_future_frames, device=self.device) # [num_future_frames]
        frame_ids = self._frame_ids[env_ids, None] + frame_offsets[None, :]    # [batch_envs, num_future_frames]
        
        root_pos = self.q_hist[frame_ids, 0:3] + self._env.scene.env_origins[env_ids][:, None, :] # [batch_envs, num_future_frames, 3]
        root_quat = self.q_hist[frame_ids, 3:7] # [batch_envs, num_future_frames, 4]
        joint_pos = self.q_hist[frame_ids, 7:]       # [batch_envs, num_future_frames, 29]
        joint_vel = self.qdot_hist[frame_ids, 6:]    # [batch_envs, num_future_frames, 29]

        self._command[env_ids] = torch.cat([
            root_pos, root_quat, joint_pos, joint_vel
        ], dim=-1)

    @torch.no_grad()
    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return

        self._motion_ids[env_ids] = torch.randint(low=0, high=self.num_motions, size=(len(env_ids),), device=self.device)
        motion_num_frames = self.num_frames[self._motion_ids[env_ids]]
        num_valid_starts = motion_num_frames - self.cfg.num_future_frames
        if self.cfg.start_idx is not None: 
            self._time_steps[env_ids] = self.cfg.start_idx
        else:
            self._time_steps[env_ids] = (torch.rand(len(env_ids), device=self.device) * num_valid_starts).long()
        self._frame_ids[env_ids] = self.get_frame_ids(self._motion_ids[env_ids], self._time_steps[env_ids])

        # TODO: Randomize robot start state
        root_pos_w = self.ref_root_pos_w[env_ids].clone()
        root_quat_w = self.ref_root_quat_w[env_ids].clone()
        root_lin_vel_w = self.ref_root_lin_vel_w[env_ids].clone()
        root_ang_vel_w = quat_apply(root_quat_w, self.ref_root_ang_vel_b[env_ids].clone())
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w], dim=-1),
            env_ids=env_ids
        )

        # TODO: Randomize joint state
        joint_pos = self.ref_joint_pos[env_ids].clone()
        joint_vel = self.ref_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids, joint_ids=self.joint_ids)

        #
        # Update
        #
        self._update_command_tensor(env_ids)
        # So far we are doing perfect initialization to a frame,
        # so we dont need to compute the target body poses
        # 
        # If we add domain randomization,
        # we need to compute the target motion

        self._resampled[env_ids] = True

    @torch.no_grad()
    def _update_command(self):

        # update command
        env_ids = (~self._resampled).nonzero(as_tuple=False).squeeze(-1)

        if env_ids.numel() > 0:
            self._time_steps[env_ids] += 1
            self._frame_ids[env_ids] = self.get_frame_ids(self._motion_ids[env_ids], self._time_steps[env_ids])


        self._update_command_tensor(None)
        self._resampled[:] = False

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
            qpos[free_joint_q_adr[0:3]] = self.ref_root_pos_w[idx].cpu().numpy()
            qpos[free_joint_q_adr[3:7]] = self.ref_root_quat_w[idx].cpu().numpy()
            qpos[joint_q_adr] = self.ref_joint_pos[idx].cpu().numpy()
            visualizer.add_ghost_mesh(qpos, model=self.ghost_model, label="ghost_%d" % idx)

    def motion_finished(self):
            return self._time_steps + self.cfg.num_future_frames >= self.num_frames[self._motion_ids]
    
    @property
    def command(self):
        return self._command

    def _update_metrics(self): pass

@dataclass(kw_only=True)
class MotionCommandCfg(CommandTermCfg):

    entity_name: str

    motions: list[str]
    num_future_frames: int

    start_frame: int
    num_frames: int
    start_idx: int | None


    def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
        return MotionCommand(self, env)

def make_commands_cfg(motions, num_future_frames=5, num_frames=2000, start_idx=None, debug_vis=False):
    motion: CommandTermCfg = MotionCommandCfg(
        entity_name="robot",
        motions=motions,
        num_future_frames=num_future_frames,

        start_frame=0,
        num_frames=num_frames,
        start_idx=start_idx,

        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=debug_vis
    )

    return { "motion": motion }
