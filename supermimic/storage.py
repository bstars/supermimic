import torch
from tensordict import TensorDict

class Buffer:
    def __init__(self, state: TensorDict, action: torch.Tensor, device):
        num_envs = action.shape[0]

        self.state_keys = state.keys()
        self.device = device

        dic = {
            key: torch.empty(
                0, 
                *(state[key].shape)
            ) 
            for key in state.keys()
        }
        dic["action"] = torch.empty([0, *action.shape], dtype=action.dtype, device=device)  # [T, num_envs, action_dim]
        dic["termination"] = torch.empty([0, num_envs], dtype=torch.bool, device=device)    # [T, num_envs]
        dic["truncated"] = torch.empty([0, num_envs], dtype=torch.bool, device=device)      # [T, num_envs]

        self.data = TensorDict(source=dic, batch_size=[0, num_envs], device=self.device)

    def __len__(self):  return self.data.batch_size[0]

    def append(self, state: TensorDict, action: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor):
        dic = {key: state[key].detach() for key in self.state_keys}
        dic["action"] = action.detach()
        dic["termination"] = terminated.detach().bool()
        dic["truncated"] = truncated.detach().bool()

        step = TensorDict(
            source=dic,
            batch_size=[self.num_envs],
            device=self.device,
        )
        self.data = torch.cat([self.data, step.unsqueeze(0)], dim=0)