import hydra
import numpy as np
import torch


class EncodedVisualDPPolicy:
    """Frozen visual DP exposed as z -> diffusion(initial_noise) -> action chunk."""

    def __init__(self, base_policy):
        self.base_policy = base_policy.eval()
        self.base_policy.requires_grad_(False)
        self.device = next(self.base_policy.parameters()).device
        if not hasattr(self.base_policy.actor, "encode_condition"):
            raise TypeError("The configured visual network has no encode_condition()")

    @torch.no_grad()
    def encode_observation(self, observation, return_numpy=True):
        cond = {
            key: torch.as_tensor(value, device=self.device, dtype=torch.float32)
            for key, value in observation.items()
        }
        encoded = self.base_policy.actor.encode_condition(cond)
        if return_numpy:
            return encoded.detach().cpu().numpy().astype(np.float32, copy=False)
        return encoded

    @torch.no_grad()
    def __call__(self, encoded_obs, initial_noise, return_numpy=True):
        encoded_obs = torch.as_tensor(
            encoded_obs, device=self.device, dtype=torch.float32
        )
        initial_noise = torch.as_tensor(
            initial_noise, device=self.device, dtype=torch.float32
        )
        cond = {
            # DiffusionModel.forward() uses state only to determine batch size.
            "state": encoded_obs,
            "encoded_state": encoded_obs,
            "noise_action": initial_noise,
        }
        samples = self.base_policy(cond=cond, deterministic=True)
        actions = samples.trajectories.detach()
        if return_numpy:
            return actions.cpu().numpy()
        return actions


def load_encoded_visual_policy(cfg):
    model = hydra.utils.instantiate(cfg.model).eval()
    return EncodedVisualDPPolicy(model)
