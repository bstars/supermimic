import time
import torch
from torch import nn
from mjlab.viewer import ViserPlayViewer
from mjlab.envs import ManagerBasedRlEnvCfg, ManagerBasedRlEnv
from tensordict import TensorDict
from mjlab.utils.lab_api.math import quat_inv, quat_conjugate, quat_mul, axis_angle_from_quat, yaw_quat, quat_apply
from rsl_rl.modules import EmpiricalNormalization


from tasks.motion_tracking.env import make_env_cfg
from tasks.motion_tracking.commands import MotionCommandTerm
from supermimic.actor_critic import PolicyNetwork, Encoder, CriticNetwork
from supermimic.dynamics import GenCoordDynamics
from supermimic.storage import Buffer
from supermimic.kinematics import ForwardKinematics
from utils import relative_pose, construct_mlp


import g1
import tasks.motion_tracking.rewards as mt_rewards


class SuperMimic():
    """
    TODO: Add empirical observation normalization
    """
    def __init__(self, env_cfg, device="cuda:0", compile=False):        
        self.env = ManagerBasedRlEnv(env_cfg, device, render_mode=None)
        self.motion_cmd_term: MotionCommandTerm = self.env.command_manager.get_term("motion")
        self.obs, extras = self.env.reset()

        self.viewer = None
        if self.motion_cmd_term.cfg.debug_vis:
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
        # Constants
        #
        self.device = device
        self.sim_ctx_dim = self.obs['sim_ctx'].shape[1]
        self.action_dim = self.env.action_manager.total_action_dim
        self.proprio_dim = self.obs["proprio"].shape[-1]
        self.latent_dim = 128
        self.goal_dim = self.motion_cmd_term.goal_dim
        self.num_tracked_bodies = len(g1.G1_TRACKED_BODY_NAMES)
        self.gamma = 0.99
        self.max_reward = 5 * self.env.step_dt
        self.max_value = self.max_reward / (1.0 - self.gamma) 
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/policy_learner.py#L147-L168

        self.proprio_noise_bounds = torch.tensor(
            [0.2] * 3       # base angular velocity
            + [0.05] * 3    # projected gravity
            + [0.01] * 29   # joint position
            + [0.5] * 29    # joint velocity
            + [0.0] * 29,   # previous action
            device=device,
        )

        action_term = self.env.action_manager.get_term("joint_pos")
        self.action_offset = action_term._offset[0].clone()
        self.action_scale = action_term.scale[0].clone()
        

        robot = self.env.scene["robot"]
        joint_ids, _ = robot.find_joints(g1.G1_JOINT_NAMES, preserve_order=True)
        self.default_joint_pos = robot.data.default_joint_pos[0, joint_ids].clone()
        self.default_joint_vel = robot.data.default_joint_vel[0, joint_ids].clone()
        self.soft_joint_pos_limits = robot.data.soft_joint_pos_limits[0, joint_ids].clone()

        #
        # Proprioception observation
        #
        self.proprio_H = 10
        proprio = self.add_proprio_noise(self.obs["proprio"])
        self.proprio_history = proprio[:, None, :].repeat(1, self.proprio_H, 1) # [num_env, proprio_H, proprio_dim]
        

        #
        # Training setup for world model
        #
        self.wm_training_H = 12
        self.wm_training_batch = 1024

        #
        # Training setup for policy
        #
        self.pi_training_H = 32
        self.pi_training_batch = 2048

        #
        # Initialize data buffer
        #
        self.buffer = Buffer(
            self.obs, 
            torch.zeros([self.env.num_envs, self.action_dim]), # dummy action for initialization
            device=device,
            capacity=1024
        )

        # 
        # Dynamics
        #
        self.dynamics = GenCoordDynamics(
            num_joints=29, 
            dt=self.env.step_dt, 
            decimation=self.env.cfg.decimation
        )

        self.dynamics_network = construct_mlp([
            self.dynamics.rep_state_dim + self.action_dim + self.sim_ctx_dim,
            1024, 2048, 2048, 1024,
            self.dynamics.prediction_dim
        ]).to(device)

        self.wm_optimizer = torch.optim.Adam(self.dynamics_network.parameters(), lr=2e-4)

        #
        # Actor
        #
        self.motion_encoder = Encoder(self.goal_dim, [1024, 512, 128], self.latent_dim).to(device)
        self.policy = PolicyNetwork(
            latent_dim=self.latent_dim,
            proprio_H=self.proprio_H,
            proprio_dim=self.proprio_dim,
            hidden_dims=[1024, 512, 256, 128],
            action_dim=self.action_dim
        ).to(device)

        self.pi_params = [
            *self.policy.parameters(),
            *self.motion_encoder.parameters(),
        ]

        self.pi_optimizer = torch.optim.Adam(self.pi_params, lr=2e-4)

        #
        # Critic
        #
        self.critic = CriticNetwork(
            self.goal_dim,
            self.dynamics.rep_state_dim,
            self.sim_ctx_dim,
            hidden_dims=[1024, 256, 128]
        ).to(device)
        self.v_optimizer =  torch.optim.Adam(self.critic.parameters(), lr=2e-4)

        #
        # Forward kinematics
        #
        self.fk = ForwardKinematics(
            self.env.sim.mj_model,
            body_names=g1.G1_TRACKED_BODY_NAMES,
            namespace="robot"
        ).to(device)

        #
        # Training statistics
        #
        self.current_episode_return = torch.zeros(self.env.num_envs, dtype=torch.float32, device=device)
        self.last_episode_return = torch.zeros(self.env.num_envs, dtype=torch.float32, device=device)

        #
        # Normalizer
        #
        self.normalizers = nn.ModuleDict({
            "rep_state": EmpiricalNormalization(self.dynamics.rep_state_dim),
            "action": EmpiricalNormalization(self.action_dim),
            "goal": EmpiricalNormalization(self.goal_dim),
            "proprio": EmpiricalNormalization(self.proprio_dim),
            "sim_ctx": EmpiricalNormalization(self.sim_ctx_dim, eps=1e-4), # use empirical normalization for sim_ctx for simplicity, official code normalize by range
        }).to(self.device)

        if compile:
            self.fk.compile(fullgraph=True, dynamic=False)
            self.wm_step = torch.compile(self.wm_step, fullgraph=True, dynamic=False)
    
    def add_proprio_noise(self, proprio: torch.Tensor):
        noise = (2.0 * torch.rand_like(proprio) - 1.0) * self.proprio_noise_bounds
        return proprio + noise.detach()

    @torch.no_grad()
    def update_normalizers(self, full_state, action, goal, proprio, sim_ctx):
        n = self.normalizers
        n["rep_state"].update(self.dynamics.full_to_rep(full_state))
        n["action"].update(action)
        n["goal"].update(goal)
        n["proprio"].update(proprio)
        n["sim_ctx"].update(sim_ctx)

    def actor_step(self, goal, history):
        n = self.normalizers
        latent = self.motion_encoder(n["goal"](goal))
        return self.policy(latent, n["proprio"](history))

    def wm_step(self, rep_state, aux_state, sim_ctx, action):
        n = self.normalizers

        # we directly use policy output action as input to world model,
        # instead of raw action (action * action_scale + action_offset)
        x = torch.cat([
            n["rep_state"](rep_state),
            n["action"](action),
            n["sim_ctx"](sim_ctx),
        ], dim=-1)

        prediction = self.dynamics_network(x)
        next_aux_state, next_rep_state = self.dynamics.apply_prediction(
            aux_state, rep_state, prediction
        )
        return next_rep_state, next_aux_state

    @torch.no_grad()
    def collect_data(self, num_steps):
        
        for _ in range(num_steps):

            start = time.perf_counter()

            # assemble goal
            full_state = self.obs["full_state"]
            motion = self.obs["motion"]
            rob_root_pos_w, rob_root_quat_w, _, _, _, _  = self.dynamics.decompose_full_state(full_state)
            goal = self.motion_cmd_term.compute_goal(motion, rob_root_pos_w, rob_root_quat_w, rel_pos="robot")

            # query actor and save data
            action = self.actor_step(goal, self.proprio_history)

            next_obs, reward, terminated, truncated, extras = self.env.step(action)
            self.buffer.append(self.obs, action, terminated, truncated)

            # update statistics
            done = terminated | truncated
            self.current_episode_return += reward

            self.last_episode_return = torch.where(
                done,
                self.current_episode_return,
                self.last_episode_return,
            )
            self.current_episode_return.masked_fill_(done, 0.0)

            if self.policy.training:
                self.update_normalizers(self.obs["full_state"], action, goal, self.proprio_history[:, -1], self.obs["sim_ctx"])

            # update observation
            newest = self.add_proprio_noise(next_obs["proprio"])[:, None, :]  # [num_envs, 1, proprio_dim]
            history = torch.cat([self.proprio_history[:, 1:], newest], dim=1)
            self.proprio_history = torch.where(done[:, None, None], newest, history)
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
            _rep_state, _aux_state = self.wm_step(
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
        self.dynamics_network.train().requires_grad_(True)

        data = self.buffer.sample_segments(self.wm_training_batch, self.wm_training_H)
        full_state_true = data["full_state"] # [H, batch, full_state_dim]
        action = data["action"]             # [H, batch, action_dim]
        sim_ctx = data["sim_ctx"]           # [H, batch, ctx_dim]
        terminated = data["terminated"]     # [H, batch]
        truncated = data["truncated"]       # [H, batch]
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


        self.wm_optimizer.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(
            self.dynamics_network.parameters(),
            max_norm=1.0,
        )

        self.wm_optimizer.step()
        return loss.detach()

    def rollout_pi_train(
        self, 
        full_state: torch.Tensor, 
        proprio_history: torch.Tensor, 
        sim_ctx: torch.Tensor,
        motion: torch.Tensor
    ):

        """
        :param full_state: [batch, full_state_dim]
        :param proprio_history: [batch, proprio_H, proprio_dim]
        :param sim_ctx: [batch, sim_ctx_dim]
        :param motion: [batch, 2]

        :return full_state_traj: [T+1, batch, full_state_dim]
        :return action_traj: [T, batch, action_dim]
        :return truncated_traj: [T, batch]
        """
        batch_size, _ = full_state.shape
        motion = motion.clone()
        current_full_state = full_state
        current_proprio_history = proprio_history
        full_state_traj = []
        action_traj = []
        truncated_traj = [] # truncation due to motion termination

        for _ in range(self.pi_training_H):

            #
            # Actor computation
            #
            rob_root_pos_w, rob_root_quat_w, _, _, _, _ = self.dynamics.decompose_full_state(current_full_state)
            goal = self.motion_cmd_term.compute_goal(motion, rob_root_pos_w, rob_root_quat_w, rel_pos="robot")
            action = self.actor_step(goal, current_proprio_history)

            #
            # Forward simulate world model
            #
            current_rep_state = self.dynamics.full_to_rep(current_full_state) # [batch, rep_state_dim]
            current_aux_state = self.dynamics.full_to_aux(current_full_state) # [batch, aux_state_dim]
            next_rep_state, next_aux_state = self.wm_step(
                current_rep_state, 
                current_aux_state,
                sim_ctx, 
                action
            )

            next_full_state = self.dynamics.aux_rep_to_full(next_aux_state, next_rep_state) # [batch, full_state_dim]

            # 
            # Update
            # 
            truncated = self.motion_cmd_term.motion_finished(motion)
            full_state_traj.append(current_full_state)
            action_traj.append(action)
            truncated_traj.append(truncated)

            current_full_state = next_full_state
            _, gravity, _, ang_vel, joint_pos, joint_vel = self.dynamics.decompose_rep_state(next_rep_state)

            encoder_bias = sim_ctx[:, 4:]

            next_proprio = torch.cat([
                ang_vel,
                gravity,
                joint_pos - self.default_joint_pos + encoder_bias,
                joint_vel - self.default_joint_vel,
                action,
            ], dim=-1)
            next_proprio = self.add_proprio_noise(next_proprio)

            current_proprio_history = torch.cat([
                current_proprio_history[:, 1:, :],
                next_proprio[:, None, :]
            ], dim=1)
            motion[:, 1] += (~truncated).long()

        full_state_traj.append(current_full_state)

        full_state_traj = torch.stack(full_state_traj, dim=0)
        action_traj = torch.stack(action_traj, dim=0)
        truncated_traj = torch.stack(truncated_traj, dim=0)
        return full_state_traj, action_traj, truncated_traj

    def compute_pi_training_targets(
        self,
        full_state_traj: torch.Tensor,
        sim_ctx: torch.Tensor, 
        prev_action: torch.Tensor,
        action_traj: torch.Tensor,
        motion: torch.Tensor,
        truncated_traj: torch.Tensor,
        height_threshold: float = 0.25,
        tilt_threshold: float = 0.8,
        softness: float = 0.05,
    ):  
        """
        :param full_state_traj: [pi_training_H+1, batch, full_state_dim]
        :param sim_ctx:         [batch, sim_ctx_dim]
        :param prev_action:     [batch, action_dim]
        :action_traj:           [pi_training_H, batch, action_dim]
        :motion:                [batch, 2]
        :truncated_traj:        [pi_training_H, batch]

        :return pi_return,                      [batch]
        :return critic_goal[:-1].detach(),      [pi_training_H, batch, goal_dim]
        :return rep_state_traj[:-1].detach(),   [pi_training_H, batch, rep_state_dim]
        :return value_targets,                  [pi_training_H, batch]
        :return valid,                          [pi_training_H, batch]

        
        """
        #
        # qpos_traj:        [pi_training_H+1, batch, num_tracked_body, qpos_dim]
        # qvel_traj:        [pi_training_H+1, batch, num_tracked_body, qvels_dim]
        #
        # rob_body_pos_w:       [pi_training_H+1, batch, num_tracked_body, 3]
        # rob_body_quat_w:      [pi_training_H+1, batch, num_tracked_body, 4]
        # rob_body_lin_vel_w:   [pi_training_H+1, batch, num_tracked_body, 3]
        # rob_body_ang_vel_w:   [pi_training_H+1, batch, num_tracked_body, 3]
        #
        qpos_traj, qvel_traj = self.dynamics.full_to_qpos_qvel(full_state_traj)
        rob_body_pos_w, rob_body_quat_w, rob_body_lin_vel_w, rob_body_ang_vel_w = self.fk(qpos_traj, qvel_traj)


        #
        # ref_body_pos_w:       [pi_training_H, batch, num_tracked_body, 3]
        # ref_body_quat_w:      [pi_training_H, batch, num_tracked_body, 4]
        # ref_body_lin_vel_w:   [pi_training_H, batch, num_tracked_body, 3]
        # ref_body_ang_vel_w:   [pi_training_H, batch, num_tracked_body, 3]
        #
        ref_frame_idx = self.motion_cmd_term.get_frame_idx(motion, include_future=False) # [batch]
        ref_frame_idx = ref_frame_idx[:, None] + torch.arange(0, self.pi_training_H, dtype=torch.long, device=self.device)[None, :] # [batch, pi_training_H]
        ref_frame_idx = ref_frame_idx.T # [batch, pi_training_H]
        ref_frame_idx[1:].masked_fill_(truncated_traj[:-1], 0) # prevent command out of boundary for truncated trajectory

        ref_body_pos_w = self.motion_cmd_term.ref_body_pos_w(ref_frame_idx)
        ref_body_quat_w = self.motion_cmd_term.ref_body_quat_w(ref_frame_idx)
        ref_body_lin_vel_w = self.motion_cmd_term.ref_body_lin_vel_w(ref_frame_idx)
        ref_body_ang_vel_w = self.motion_cmd_term.ref_body_ang_vel_w(ref_frame_idx)


        #
        # Reward computation
        #
        motion_reward = mt_rewards.compute_tracking_reward(
            ref_body_pos_w,
            ref_body_quat_w,
            ref_body_lin_vel_w,
            ref_body_ang_vel_w,

            rob_body_pos_w[1:], # note that we already subtracted env_origins in observation.py full state observation
            rob_body_quat_w[1:],
            rob_body_lin_vel_w[1:],
            rob_body_ang_vel_w[1:]
        ) # [pi_training_H, batch]

        action_traj = torch.cat([prev_action[None, :, :], action_traj], dim=0) # [pi_training_H+1, batch, action_dim]
        action_rate_l2 = torch.sum( (action_traj[1:] - action_traj[:-1])**2, dim=-1) # [pi_training_H, batch]

        joint_pos = qpos_traj[1:, :, 7:]  # [pi_training_H, batch, num_joints]
        lo, hi = self.soft_joint_pos_limits.unbind(dim=-1)
        joint_limit = torch.sum(
            (lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0),
            dim=-1
        )  # [pi_training_H, batch]

        rewards = self.env.step_dt * (motion_reward - 0.1 * action_rate_l2 - 2.0 * joint_limit) # [pi_training_H, batch]

        #
        # Termination probability computation
        #
        # Compute the z-component of projected gravity in the anchor body frame.
        #
        # Given a unit quaternion q = (w, x, y, z), the body-to-world
        # rotation matrix is:
        #
        #        [ 1-2(y²+z²)   2(xy-wz)     2(xz+wy)   ]
        # R(q) = [ 2(xy+wz)     1-2(x²+z²)   2(yz-wx)   ]
        #        [ 2(xz-wy)     2(yz+wx)     1-2(x²+y²) ]
        #
        # Normalized gravity in the world frame: g_w = [0, 0, -1]^T
        #
        # Transform gravity into the body frame:
        #   g_b = R(q)^T @ g_w
        #   g_b,z = -R[2, 2]
        #         = -(1 - 2(x² + y²))
        #         = 2(x² + y²) - 1
        #
        # This is equivalent to quat_apply_inverse(q, g_w)[..., 2],
        # without computing the full projected gravity vector.
        #

        ref_gravity_z = 2.0 * ref_body_quat_w[:,:,0,1:3].square().sum(dim=-1) - 1.0
        rob_gravity_z = 2.0 * rob_body_quat_w[1:,:,0,1:3].square().sum(dim=-1) - 1.0
        tilt_error = (ref_gravity_z - rob_gravity_z).abs()
        height_error = (ref_body_pos_w[:,:,0,2] - rob_body_pos_w[1:,:,0,2]).abs()

        normalized_error = torch.maximum(height_error / height_threshold, tilt_error / tilt_threshold)
        term_prob = torch.sigmoid((normalized_error - 1.0) / softness) # [...,]

        #
        # Compute critic value targets
        #
        
        _motion = motion.expand(self.pi_training_H + 1, -1, -1).clone() # [pi_training_H+1, batch, 2]
        _motion[:, :, 1] += torch.arange(self.pi_training_H + 1, device=motion.device)[:, None]
        _motion[1:].masked_fill_(truncated_traj[..., None], 0)

        critic_goal = self.motion_cmd_term.compute_goal(
            _motion.reshape(-1, 2),
            rob_root_pos_w=qpos_traj[..., 0:3].reshape(-1, 3),
            rob_root_quat_w=qpos_traj[..., 3:7].reshape(-1, 4),
            rel_pos="robot"
        ).reshape([self.pi_training_H+1, self.pi_training_batch, -1]) # [pi_training_H+1, batch, goal_dim]
        rep_state_traj = self.dynamics.full_to_rep(full_state_traj) # [pi_training_H+1, batch, rep_state_dim]

        valid = ~truncated_traj  # [H, batch]
        bootstrap_idx = valid.long().sum(dim=0)  # [batch]
        batch_idx = torch.arange(self.pi_training_batch, device=rewards.device)

        bootstrap_value = self.critic(
            critic_goal[bootstrap_idx, batch_idx],
            rep_state_traj[bootstrap_idx, batch_idx],
            sim_ctx
        )  # [batch]

        #
        # Compute multi-step returns for actor and critic training
        #
        # Official implementation:
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/policy_learner.py#L33-L42
        # https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/policy_learner.py#L145-L175
        #
        # Actor:
        #   G_K = min(V(s_K), V_max)
        #   G_t = r_t + gamma * (1 - p_t) * G_{t+1}
        #   J_pi = G_0
        #
        # Critic (without gradients):
        #   G_K = V(s_K)
        #   G_t = r_t + gamma * (1 - p_t) * G_{t+1}
        #   V_target_t = min(G_t, V_max)
        #

        pi_return = bootstrap_value.clamp(max=self.max_value)
        critic_return = bootstrap_value.detach()
        value_targets = torch.empty_like(rewards)

        for t in reversed(range(self.pi_training_H)):
            discount = self.gamma * (1.0 - term_prob[t])

            # Actor return
            pi_return = torch.where(valid[t], rewards[t] + discount * pi_return, pi_return)

            # Critic return
            with torch.no_grad():
                critic_return = torch.where(valid[t], rewards[t] + discount * critic_return, critic_return)
                value_targets[t] = critic_return

        value_targets = value_targets.clamp(max=self.max_value)
        value_targets.masked_fill_(~valid, 0.0)

        return (
            pi_return,                     # [batch]
            critic_goal[:-1].detach(),     # [H, batch, goal_dim]
            rep_state_traj[:-1].detach(),  # [H, batch, rep_state_dim]
            value_targets,                 # [H, batch]
            valid,                         # [H, batch]
        )

    def train_pi(self):
        self.dynamics_network.eval().requires_grad_(False)
        self.critic.eval().requires_grad_(False)

        data, proprio_history, same_as_first = self.buffer.sample_starts(
            batch=self.pi_training_batch,
            proprio_H=self.proprio_H,
        )

        # padded proprio history share the same noise
        proprio_history = self.add_proprio_noise(proprio_history)
        proprio_history = torch.where(
            same_as_first[..., None],
            proprio_history[:, :1, :],
            proprio_history,
        )

        # proprio_history [batch, proprio_H, proprio_dim]
        full_state = data["full_state"] # [batch, full_state_dim]
        sim_ctx = data["sim_ctx"]       # [batch, sim_ctx_dim]
        motion = data["motion"]         # [batch, 2]
        prev_action = proprio_history[:, -1, -self.action_dim:] # [batch, action_dim], used for reward computation


         #
        # Freeze world model and critic parameters for actor training.
        # Preserve gradients through their inputs.
        #
        self.policy.train()
        self.motion_encoder.train()
        self.dynamics_network.eval().requires_grad_(False)
        self.critic.eval().requires_grad_(False)

        #
        # Rollout imagined trajectory
        # full_state_traj:  [pi_training_H+1, batch, full_state_dim]
        # action_traj:      [pi_training_H, batch, action_dim]
        # truncated_traj:   [pi_training_H, batch]
        #
        full_state_traj, action_traj, truncated_traj = self.rollout_pi_train(full_state, proprio_history, sim_ctx, motion)

        #
        # Compute the loss / target needed for actor-critic training
        #
        
        sim_ctx = self.normalizers["sim_ctx"](sim_ctx) # normalize sim_ctx for critic training
        pi_return, critic_goal, rep_state_traj, value_targets, valid = self.compute_pi_training_targets(
            full_state_traj, 
            sim_ctx,
            prev_action, 
            action_traj, 
            motion,
            truncated_traj
        ) 

        #
        # Actor training
        #
        active = valid.any(dim=0) # [batch]
        if not active.any():
            zero = pi_return.new_zeros(())
            return zero, zero

        pi_loss = -pi_return[active].mean()

        self.pi_optimizer.zero_grad(set_to_none=True)
        pi_loss.backward()

        nn.utils.clip_grad_norm_(self.pi_params, max_norm=1.0)
        nn.utils.clip_grad_value_(self.pi_params, clip_value=0.1)

        self.pi_optimizer.step()


        #
        # Critic training
        #
        self.critic.train().requires_grad_(True)
        t, b = valid.nonzero(as_tuple=True)

        goal = critic_goal[t, b]          # [N, goal_dim]
        rep_state = rep_state_traj[t, b]  # [N, rep_state_dim]
        ctx = sim_ctx[b]                  # [N, sim_ctx_dim]
        targets = value_targets[t, b]     # [N]

        # Construct minibatches
        n = targets.numel()
        perm = torch.randperm(n, device=targets.device)
        batches = perm.tensor_split(min(4, n))

        v_losses = []

        for _ in range(5):
            for idx in batches:

                value = self.critic(goal[idx], rep_state[idx], ctx[idx])
                v_loss = (value - targets[idx]).square().mean()

                self.v_optimizer.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
                self.v_optimizer.step()
                v_losses.append(v_loss.detach())

        return pi_loss.detach(), torch.stack(v_losses).mean().detach()
    
    def train(self, iterations=10000):
        self.collect_data(16)

        for i in range(iterations):
            self.collect_data(2)

            wm_loss = sum(self.train_wm() for _ in range(10)) / 10
            pi_loss, v_loss = self.train_pi()

            if i % 10 == 0:
                print(f"Iter {i} | WM: {wm_loss.item():.4f} | "
                    f"Actor: {pi_loss.item():.4f} | Critic: {v_loss.item():.4f} | "
                    f"Reward: {self.last_episode_return.mean().item():.4f}")

    def save(self, fname):
        ckpt = {
            "world_model": self.dynamics_network.state_dict(),
            "motion_encoder": self.motion_encoder.state_dict(),
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "wm_optimizer": self.wm_optimizer.state_dict(),
            "policy_optimizer": self.pi_optimizer.state_dict(),
            "critic_optimizer": self.v_optimizer.state_dict(),
            "normalizers": self.normalizers.state_dict(),
        }
        torch.save(ckpt, fname)

    def load(self, fname):
        ckpt = torch.load(fname, map_location="cpu", weights_only=True)

        self.dynamics_network.load_state_dict(ckpt["world_model"])
        self.motion_encoder.load_state_dict(ckpt["motion_encoder"])
        self.policy.load_state_dict(ckpt["policy"])
        self.critic.load_state_dict(ckpt["critic"])
        
        self.wm_optimizer.load_state_dict(ckpt["wm_optimizer"])
        self.pi_optimizer.load_state_dict(ckpt["policy_optimizer"])
        self.v_optimizer.load_state_dict(ckpt["critic_optimizer"])
        self.normalizers.load_state_dict(ckpt["normalizers"])

if __name__ == '__main__':

    motions = [
        "walk1_subject2",
        "dance1_subject2",
        "fight1_subject2",
    ]
    env_cfg = make_env_cfg(
        num_envs=4096,
        env_spacing=2.0,
        motions=motions,
        num_future_frames=10,
        num_future_spacing=5,
        data_num_frames=5000,
        debug_vis=False
    )
    supermimic = SuperMimic(env_cfg, device="cuda:0", compile=True)
    supermimic.train(5000)
    supermimic.save("./mimic.pth")