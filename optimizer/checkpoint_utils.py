import torch


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_device(v, device) for v in value)
    return value


class ExactStateLoadMixin:
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        saved_ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        live_params = [p for g in self.param_groups for p in g["params"]]
        id_map = dict(zip(saved_ids, live_params))
        for key, value in state_dict["state"].items():
            p = id_map.get(key)
            if p is not None:
                self.state[p] = move_to_device(value, p.device)
