import torch
from tensordict import TensorDict

class Buffer:
    """
    The keys contains:
        proprio
        full_state
        sim_ctx
        motion
        action
        terminated
        truncated
    """
    def __init__(self, obs: TensorDict, action: torch.Tensor, device):
        self.num_envs = num_envs = action.shape[0]
        self.state_keys = obs.keys()
        self.device = device

        dic = {
            key: torch.empty(
                (0, *obs[key].shape),
                dtype=obs[key].dtype,
                device=device,
            )
            for key in obs.keys()
        }
        dic["action"] = torch.empty([0, *action.shape], dtype=action.dtype, device=device)  # [T, num_envs, action_dim]
        dic["terminated"] = torch.empty([0, self.num_envs], dtype=torch.bool, device=device)    # [T, num_envs]
        dic["truncated"] = torch.empty([0, self.num_envs], dtype=torch.bool, device=device)      # [T, num_envs]

        self.data = TensorDict(source=dic, batch_size=[0, self.num_envs], device=self.device)

    def __len__(self):  return self.data.batch_size[0]

    def append(self, obs: TensorDict, action: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor):
        dic = {key: obs[key].detach() for key in self.state_keys}
        dic["action"] = action.detach()
        dic["terminated"] = terminated.detach().bool()
        dic["truncated"] = truncated.detach().bool()

        step = TensorDict(
            source=dic,
            batch_size=[self.num_envs],
            device=self.device,
        )
        self.data = torch.cat([self.data, step.unsqueeze(0)], dim=0)

    def sample_segments(self, batch: int, H):
        """
        Sample segments of trajectories. Each [H] might contain segments from multiple trajectories
        :param batch: batch size
        :param H: horizon

        :return: TensorDict with shape [H, batch, xxx]

            proprio: [H, batch, proprio_dim]
            full_state: [H, batch, full_state_dim]
            sim_ctx: [H, batch, ctx_dim]
            motion: [H, batch, 2]
            action: [H, batch, action_dim]
            terminated: [H, batch]
            truncated: [H, batch]
        """

        env_ids = torch.randint(
            self.num_envs, (batch,), device=self.device
        )
        starts = torch.randint(
            len(self) - H + 1, (batch,), device=self.device
        )

        # [horizon, batch]: consecutive timesteps within each column.
        time_ids = (
            starts[None, :]
            + torch.arange(H, device=self.device)[:, None]
        )

        # Broadcast environment indices over time, preserving each trajectory.
        # data[h, b] = self.data[time_ids[h, b], env_ids[0, b]]
        data = self.data[time_ids, env_ids[None, :]] 

        return data

    def sample_starts(self, batch: int, proprio_H: int):
        """
        Sample trajectory initial states with computed proprio_history

        We don't care about the truncation / termination after the sampled starts, it will be dealt by
        reference motion boundary

        :param batch: batch size
        :param proprio_H: proprio history length

        :return data: TensorDict with shape [batch, xxx]
            proprio: [batch, proprio_dim] (should not be used)
            full_state: [batch, full_state_dim]
            sim_ctx: [batch, ctx_dim]
            motion: [batch, 2]
            action: [batch, action_dim] (should not be used)
            terminated: [batch] (should not be used)
            truncated: [batch] (should not be used)

        :return proprio_history: torch.Tensor, [batch, proprio_H, proprio_dim]
        """
        env_ids = torch.randint(self.num_envs, (batch,), device=self.device)
        starts = torch.randint(len(self), (batch,), device=self.device)
        data = self.data[starts, env_ids]

        #
        # Build proprio history
        #
        offsets = torch.arange(1 - proprio_H, 1, device=self.device)
        time_ids = (starts[:, None] + offsets).clamp_min(0)  # [batch, proprio_H]
        env_ids = env_ids[:, None] # [batch, 1]


        done = torch.logical_or(
            self.data["terminated"][time_ids, env_ids],
            self.data["truncated"][time_ids, env_ids]
        ) # [batch, proprio_H]
        done[:, -1] = False  # The sampled start is always usable.

        needs_pad = done.flip(1).cummax(dim=1).values.flip(1) # [batch, proprio_H], something like [True, True, False, False, Falses] for each instance
        first_valid = needs_pad.sum(dim=1, keepdim=True) # [batch, 1]
        first_time = time_ids.gather(1, first_valid) # [batch, 1]
        history_ids = torch.maximum(time_ids, first_time)
        proprio_history = self.data["proprio"][history_ids, env_ids]

        return data, proprio_history
