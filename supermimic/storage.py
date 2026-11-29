import torch
from tensordict import TensorDict

class Buffer:
    def __init__(self, num_envs, state_dim, action_dim, reference_dim, context_dim, device="cpu"):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.data = TensorDict(
            {
                "state": torch.empty(num_envs, 0, state_dim),
                "reference": torch.empty(num_envs, 0, reference_dim),
                "action": torch.empty(num_envs, 0, action_dim),
                "reward": torch.empty(num_envs, 0),
                "terminated": torch.empty(num_envs, 0, dtype=torch.bool),
                "truncated": torch.empty(num_envs, 0, dtype=torch.bool),
                "context": torch.empty(num_envs, 0, context_dim)
            }, 
            batch_size=[num_envs, 0], 
            device=self.device
        )

    def __len__(self): return self.data.batch_size[1]

    def __getitem__(self, index): return self.data[index]

    def append(self, state, reference, action, reward, terminated, truncated, context):
        """
        :param state: torch.Tensor, [batch, state_dim]
        :param reference: torch.Tensor, [batch, reference_dim]
        :param action: torch.Tensor, [batch, action]
        :param terminated: torch.Tensor, [batch,]
        :param truncated: torch.Tensor, [batch,]
        :param context: torch.Tensor, [batch, context]
        """
        transitions = TensorDict(
            {
                "state": state,
                "reference": reference,
                "action": action,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "context": context
            },
            batch_size=[self.num_envs],
            device=self.device
        )
        self.data = torch.cat(
            [self.data, transitions.detach().unsqueeze(1)],
            dim=1,
        )
