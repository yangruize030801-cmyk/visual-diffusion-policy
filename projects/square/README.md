# Square

Task-specific configuration, image reconstruction, preprocessing, and evaluation code for the dual-RGB Square experiments.

| Component | Path |
|---|---|
| Visual Diffusion Policy | [`config/dp.yaml`](config/dp.yaml) |
| Visual DSRL-NA | [`config/dsrl.yaml`](config/dsrl.yaml) |
| Robomimic environment | [`config/env.json`](config/env.json) |
| Shared visual DSRL code | [`../shared/visual_dsrl/source`](../shared/visual_dsrl/source) |

Square uses agent-view and wrist-camera RGB observations, 9D robot proprioception, a 7D action, and a four-step action chunk.
