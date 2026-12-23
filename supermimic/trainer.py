import time
import torch
from torch import nn
from mjlab.viewer import ViserPlayViewer
from mjlab.envs import ManagerBasedRlEnvCfg, ManagerBasedRlEnv
from tensordict import TensorDict
from mjlab.utils.lab_api.math import quat_inv, quat_conjugate, quat_mul, axis_angle_from_quat

from tasks.motion_tracking.env import make_env_cfg
from tasks.motion_tracking.commands import MotionCommandTerm
from supermimic.policy import PolicyNetwork, Encoder
from supermimic.dynamics import GenCoordDynamics, DynamicsNetwork
from supermimic.storage import Buffer
from utils import relative_pose

import g1



class SuperMimic():
    """
    
    Policy input is proprioception history, each containing:
        [root_ang_vel_b, projected_gravity, rel_joint_pos, rel_joint_vel, prev_action]
    
    """
    def __init__(self, num_envs, device="cuda:0", debug_vis=False):
        num_future_frames = 5
        cfg = make_env_cfg(
            num_envs=num_envs,
            env_spacing=2.0,
            motions=["walk1_subject1"],
            num_future_frames=num_future_frames,
            num_future_spacing=10,
            data_num_frames=2000,
            debug_vis=debug_vis
        )
        self.env = ManagerBasedRlEnv(cfg, device, render_mode=None)
        self.motion_cmd_term: MotionCommandTerm = self.env.command_manager.get_term("motion")
        self.obs, extras = self.env.reset()

        self.viewer = None
        if debug_vis:
            zero_action = torch.zeros(
                (self.env.num_envs, self.env.action_manager.total_action_dim),
                device=device,
            )
            
            self.viewer = ViserPlayViewer(
                env=self.env,
                policy=lambda _: zero_action,
            )
            self.viewer.setup()

        #
        # constants
        #
        self.device = device
        self.sim_ctx_dim = self.obs['sim_ctx'].shape[1]
        self.action_dim = self.env.action_manager.total_action_dim
        self.proprio_dim = self.obs["proprio"].shape[-1]
        self.motion_cmd_dim = self.motion_cmd_term._command.shape[-1]
        self.latent_dim = 32


        action_term = self.env.action_manager.get_term("joint_pos")
        self.action_offset = action_term._offset[0].clone()
        self.action_scale = action_term.scale[0].clone()

        robot = self.env.scene["robot"]
        joint_ids, _ = robot.find_joints(g1.G1_JOINT_NAMES, preserve_order=True)
        self.default_joint_pos = robot.data.default_joint_pos[0, joint_ids].clone()
        self.default_joint_vel = robot.data.default_joint_vel[0, joint_ids].clone()

        #
        # Proprioception observation
        #
        self.proprio_H = 5
        self.proprio = self.obs["proprio"][:, None, :].repeat(1, self.proprio_H, 1) # [num_env, proprio_H, proprio_dim]
        

        #
        # Training setup for world model
        #
        self.wm_training_H = 8
        self.wm_training_batch = 64

        #
        # Training setup for policy
        #
        self.pi_training_H = 20 
        self.pi_training_batch = 32

        #
        # Initialize data buffer
        #
        self.buffer = Buffer(
            self.obs, 
            torch.zeros([self.env.num_envs, self.action_dim]), # dummy action for initialization
            device=device
        )

        #
        # Policy
        #
        self.motion_encoder = Encoder(9 * num_future_frames + self.motion_cmd_dim, [512, 512], self.latent_dim).to(device)

        self.policy = PolicyNetwork(
            latent_dim=self.latent_dim,
            proprio_H=self.proprio_H,
            proprio_dim=self.proprio_dim,
            hidden_dims=[1024, 1024],
            action_dim=self.action_dim
        ).to(device)

        #
        # Dynamics
        #
        self.dynamics = GenCoordDynamics(
            num_joints=29, 
            dt=self.env.step_dt, 
            decimation=self.env.cfg.decimation
        )

        self.dynamics_network = DynamicsNetwork(
            self.dynamics,
            action_dim=self.action_dim,
            sim_ctx_dim=self.sim_ctx_dim,
            action_offset=self.action_offset,
            action_scale=self.action_scale,
            device=self.device,
        ).to(self.device)

        self.wm_optimizer = torch.optim.Adam(
            self.dynamics_network.parameters(), lr=3e-4, weight_decay=1e-3
        )


    @torch.no_grad()
    def collect_data(self, num_steps):
        
        for _ in range(num_steps):

            start = time.perf_counter()

            # assemble goal
            full_state = self.obs["full_state"]
            rob_pos_w, rob_quat_w, _, _, _, _  = self.dynamics.decompose_full_state(full_state)
            ref_pos_w = self.motion_cmd_term.ref_root_pos_w()
            ref_quat_w = self.motion_cmd_term.ref_root_quat_w()
            rel_pose = relative_pose(
                ref_pos_w,
                ref_quat_w,
                rob_pos_w[:, None, :],
                rob_quat_w[:, None, :].expand_as(ref_quat_w),
            )  # [num_envs, num_future_frames, 9]

            goal = torch.cat([rel_pose.flatten(1), self.motion_cmd_term.command], dim=-1)
            latent = self.motion_encoder(goal)
            action = self.policy(latent, self.proprio)
            # print(action.shape)
            next_obs, _, terminated, truncated, extras = self.env.step(action)
            self.buffer.append(self.obs, action, terminated, truncated)

            done = terminated | truncated
            newest = next_obs["proprio"][:, None, :]  # [num_envs, 1, proprio_dim]
            history = torch.cat([self.proprio[:, 1:], newest], dim=1)
            self.proprio = torch.where(done[:, None, None], newest, history)
            self.obs = next_obs

            # optional visualization
            if self.viewer is not None:
                self.viewer.sync_env_to_viewer()
    
                # Limit playback to approximately real time.
                remaining = self.env.step_dt - (time.perf_counter() - start)
                if remaining > 0:
                    time.sleep(remaining)
            

    def rollout_wm_train(
        self,
        full_state: torch.Tensor,
        action: torch.Tensor,
        sim_ctx: torch.Tensor,
        dones: torch.Tensor
    ):
        """
        Rollout trajectory with given action for world model training
        Note that the data might not coming from a continuous trajectory

        :param full_state: [T, batch, full_state_dim]
        :param actions: [T, batch, action_dim]
        :param dones: [T, batch]

        :return full_state_pred: [T, batch, full_state_dim]
        """
        rep_state = self.dynamics.full_to_rep(full_state) # [T, batch, rep_state_dim]
        aux_state = self.dynamics.full_to_aux(full_state) # [T, batch, aux_state_dim]
        

        rep_state_pred = [rep_state[0]]
        aux_state_pred = [aux_state[0]]

        for t in range(action.shape[0]-1):
            _rep_state, _aux_state = self.dynamics_network(
                rep_state_pred[-1], 
                aux_state_pred[-1],
                sim_ctx[t],
                action[t]
            )
            _rep_state = torch.where(dones[t][:, None], rep_state[t+1], _rep_state)
            _aux_state = torch.where(dones[t][:, None], aux_state[t+1], _aux_state)

            rep_state_pred.append(_rep_state)
            aux_state_pred.append(_aux_state)

        rep_state_pred = torch.stack(rep_state_pred, dim=0)
        aux_state_pred = torch.stack(aux_state_pred, dim=0)
        full_state_pred = self.dynamics.aux_rep_to_full(aux_state_pred, rep_state_pred)

        return full_state_pred

    def train_wm(self):
        data = self.buffer.sample_segments(self.wm_training_batch, self.wm_training_H)
        full_state_true = data["full_state"] # [H, batch, full_state_dim]
        action = data["action"] # [H, batch, action_dim]
        sim_ctx = data["sim_ctx"] # [H, batch, ctx_dim]
        terminated = data["terminated"] # [H, batch]
        truncated = data["truncated"] # [H, batch]
        dones = torch.logical_or(terminated, truncated)

        full_state_pred = self.rollout_wm_train(full_state_true, action, sim_ctx, dones) # [H, batch, full_state_dim]

        root_pos_w_true, root_quat_w_true, joint_pos_true, _, _, joint_vel_true = self.dynamics.decompose_full_state(full_state_true)
        root_pos_w_pred, root_quat_w_pred, joint_pos_pred, _, _, joint_vel_pred = self.dynamics.decompose_full_state(full_state_pred)
        #
        # World model training loss only contains (root_pos_w, root_quat_w, joint_pos, joint_vel)
        # root linear/angualr velocity are implicitly learned from multui-step rollout
        #   
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/wm_learner.py#L169
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L482
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/representations.py#L130
        #

        dq = quat_mul(root_quat_w_pred[1:], quat_inv(root_quat_w_true[1:]))
        angle = 2 * torch.atan2(dq[..., 1:].norm(dim=-1), dq[..., 0].abs())   # [H-1, batch]

        loss_per_step = (
            (root_pos_w_pred[1:] - root_pos_w_true[1:]).square().sum(-1) / 0.01**2
            + angle.square() / 0.02**2
            + (joint_pos_pred[1:] - joint_pos_true[1:]).square().sum(-1) / 0.1**2
            + (joint_vel_pred[1:] - joint_vel_true[1:]).square().sum(-1) / 3.14**2
        ) / (3 + 3 + 2 * self.dynamics.num_joints) # [H-1, batch]

        valid = ~dones[:-1]
        loss =(loss_per_step * valid).sum() / valid.sum().clamp_min(1)


        self.wm_optimizer.zero_grad()
        loss.backward()
        self.wm_optimizer.step()
        return loss.item()


    def rollout_policy_train(
        self, 
        full_state: torch.Tensor, 
        proprio_history: torch.Tensor, 
        sim_ctx: torch.Tensor,
        motion_idx: torch.Tensor, 
        time_steps: torch.Tensor
    ):

        """
        full_state: [batch, full_state_dim]
        proprio_history: [batch, proprio_H, proprio_dim]
        motion_idx: [batch,]
        time_steps: [batch]
        """
        batch_size, _ = full_state.shape
        current_full_state = full_state
        current_proprio_history = proprio_history
        full_state_traj = []
        frame_idx_traj = []
        truncated = [] # truncation due to motion termination

        for _ in range(self.pi_training_H):
            #
            # assemble goal
            #
            frame_idx = self.motion_cmd_term.get_frame_idx(motion_idx, time_steps, include_future=True) # [batch, num_future_frames]
            ref_pos = self.motion_cmd_term.ref_root_pos_w(frame_idx[:, 0]) # [batch, 3]
            cmd = self.motion_cmd_term.compute_command(frame_idx) # [batch, ]
            print(cmd.shape)

            root_pos_w, root_quat_w, _, _, _, _ = self.dynamics.decompose_full_state(current_full_state)

    def train_policy(self):
        data, proprio_history = self.buffer.sample_starts(batch=self.pi_training_batch, proprio_H=self.proprio_H)

        # proprio_history [batch, proprio_H, proprio_dim]
        full_state = data["full_state"] # [batch, full_state_dim]
        sim_ctx = data["sim_ctx"] # [batch, sim_ctx_dim]
        motion = data["motion"] # [batch, 2]

        self.rollout_policy_train(full_state, proprio_history, sim_ctx, motion[:, 0], motion[:, 1])
        

    
    def train(self, iterations=1):


        #
        # Initial data collection
        #
        self.collect_data(64)

        # self.buffer.sample_starts(4, self.proprio_H)

        for _ in range(iterations):


            #
            # Train world model
            #

            wm_loss = self.train_wm()
            print(wm_loss)

            #
            # Train policy
            # 

            self.train_policy()



if __name__ == '__main__':

    # dummy test code
    supermimic = SuperMimic(num_envs=4, device="cuda:0", debug_vis=False)
    supermimic.train(1)