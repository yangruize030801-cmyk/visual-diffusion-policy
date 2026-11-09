import einops
import torch

from model.common.modules import SpatialEmb
from model.diffusion.mlp_diffusion import VisionDiffusionMLP


class EncodedVisionDiffusionMLP(VisionDiffusionMLP):
    """Vision DP network with an exact, reusable frozen-condition encoder."""

    def encode_condition(self, cond):
        state = cond["state"]
        rgb = cond["rgb"]
        batch_size = state.shape[0]
        state = state.reshape(batch_size, -1)

        rgb = rgb[:, -self.img_cond_steps :]
        _, time_steps, _, height, width = rgb.shape
        if self.num_img > 1:
            rgb = rgb.reshape(batch_size, time_steps, self.num_img, 3, height, width)
            rgb = einops.rearrange(rgb, "b t n c h w -> b n (t c) h w")
        else:
            rgb = einops.rearrange(rgb, "b t c h w -> b (t c) h w")
        rgb = rgb.float()

        if self.num_img > 1:
            rgb1, rgb2 = rgb[:, 0], rgb[:, 1]
            if self.augment:
                rgb1 = self.aug(rgb1)
                rgb2 = self.aug(rgb2)
            feat1 = self.compress1(self.backbone(rgb1), state)
            feat2 = self.compress2(self.backbone(rgb2), state)
            features = torch.cat([feat1, feat2], dim=-1)
        else:
            if self.augment:
                rgb = self.aug(rgb)
            features = self.backbone(rgb)
            if isinstance(self.compress, SpatialEmb):
                features = self.compress(features, state)
            else:
                features = self.compress(features.flatten(1, -1))
        return torch.cat([features, state], dim=-1)

    def forward(self, x, time, cond, **kwargs):
        batch_size, horizon, action_dim = x.shape
        encoded = cond.get("encoded_state")
        if encoded is None:
            encoded = self.encode_condition(cond)
        encoded = encoded.reshape(batch_size, -1)

        x = x.reshape(batch_size, -1)
        time_emb = self.time_embedding(time.reshape(batch_size, 1)).reshape(
            batch_size, self.time_dim
        )
        out = self.mlp_mean(torch.cat([x, time_emb, encoded], dim=-1))
        return out.reshape(batch_size, horizon, action_dim)
