import torch
from tensordict import TensorDict


class Buffer:
    """
    Fixed-size circular replay buffer.

    The keys contain:
        proprio
        full_state
        sim_ctx
        motion
        action
        terminated
        truncated
    """
    def __init__(self, obs: TensorDict, action: torch.Tensor, device, capacity=10000):
        if capacity < 1:
            raise ValueError("capacity must be positive")

        self.num_envs = action.shape[0]
        self.state_keys = tuple(obs.keys())
        self.device = device
        self.capacity = capacity

        self._size = 0          # Number of valid timesteps
        self._write_idx = 0     # Physical index for the next insertion

        #
        # Preallocate storage
        #
        dic = {
            key: torch.empty(
                (capacity, *obs[key].shape),
                dtype=obs[key].dtype,
                device=device,
            )
            for key in self.state_keys
        }

        dic["action"] = torch.empty(
            (capacity, *action.shape), dtype=action.dtype, device=device
        )
        dic["terminated"] = torch.empty(
            (capacity, self.num_envs), dtype=torch.bool, device=device
        )
        dic["truncated"] = torch.empty_like(dic["terminated"])

        self._data = TensorDict(
            source=dic,
            batch_size=[capacity, self.num_envs],
            device=device,
        )

    def __len__(self):
        return self._size

    def _storage_ids(self, time_ids):
        """
        Convert chronological time indices to physical storage indices.

        Logical time 0 is the oldest retained timestep.
        Logical time len(self)-1 is the newest timestep.
        """
        return (self._write_idx - self._size + time_ids) % self.capacity

    @property
    def data(self):
        """
        Return valid data in chronological order.

        Mainly for debugging. May allocate a copy after wraparound.
        Avoid using this property during sampling.
        """
        if self._size < self.capacity or self._write_idx == 0:
            return self._data[:self._size]

        i = self._write_idx
        return torch.cat([self._data[i:], self._data[:i]], dim=0)

    @torch.no_grad()
    def append(
        self,
        obs: TensorDict,
        action: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor
    ):
        #
        # Write current timestep
        #
        i = self._write_idx

        for key in self.state_keys:
            self._data[key][i].copy_(obs[key])

        self._data["action"][i].copy_(action)
        self._data["terminated"][i].copy_(terminated)
        self._data["truncated"][i].copy_(truncated)

        #
        # Advance circular buffer
        #
        self._write_idx = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample_segments(self, batch: int, H):
        """
        Sample segments of trajectories.
        Each segment might contain multiple episodes.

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
        if not 1 <= H <= len(self):
            raise ValueError(f"Cannot sample H={H} from {len(self)} steps")

        env_ids = torch.randint(
            self.num_envs, (batch,), device=self.device
        )
        starts = torch.randint(
            len(self) - H + 1, (batch,), device=self.device
        )

        #
        # Construct chronological indices
        #
        time_ids = (
            starts[None, :]
            + torch.arange(H, device=self.device)[:, None]
        )  # [H, batch]

        #
        # Convert to physical storage indices
        #
        storage_ids = self._storage_ids(time_ids)
        data = self._data[storage_ids, env_ids[None, :]]

        return data

    def sample_starts(self, batch: int, proprio_H: int):
        """
        Sample trajectory initial states with computed proprio_history.

        :param batch: batch size
        :param proprio_H: proprio history length

        :return data: TensorDict with shape [batch, xxx]
            proprio: [batch, proprio_dim]
            full_state: [batch, full_state_dim]
            sim_ctx: [batch, ctx_dim]
            motion: [batch, 2]
            action: [batch, action_dim]
            terminated: [batch]
            truncated: [batch]

        :return proprio_history: [batch, proprio_H, proprio_dim]
        """
        if len(self) == 0 or proprio_H < 1:
            raise ValueError("Need a nonempty buffer and positive proprio_H")

        env_ids = torch.randint(
            self.num_envs, (batch,), device=self.device
        )
        starts = torch.randint(
            len(self), (batch,), device=self.device
        )

        data = self._data[self._storage_ids(starts), env_ids]

        #
        # Build proprio history
        #
        offsets = torch.arange(1 - proprio_H, 1, device=self.device)
        time_ids = (starts[:, None] + offsets).clamp_min(0)
        storage_ids = self._storage_ids(time_ids)  # [batch, proprio_H]

        env_ids = env_ids[:, None]  # [batch, 1]

        #
        # Find episode boundaries
        #
        done = torch.logical_or(
            self._data["terminated"][storage_ids, env_ids],
            self._data["truncated"][storage_ids, env_ids]
        )  # [batch, proprio_H]

        done[:, -1] = False  # The sampled start is always usable.

        #
        # Pad history before the most recent episode boundary
        # All index comparisons use chronological time indices.
        #
        needs_pad = done.flip(1).cummax(dim=1).values.flip(1)
        first_valid = needs_pad.sum(dim=1, keepdim=True)
        first_time = time_ids.gather(1, first_valid)

        history_ids = torch.maximum(time_ids, first_time)

        #
        # Retrieve proprio history
        #
        proprio_history = self._data["proprio"][
            self._storage_ids(history_ids), env_ids
        ]

        same_as_first = history_ids == history_ids[:, :1]
        return data, proprio_history, same_as_first