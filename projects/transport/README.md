# Transport

Task-specific configuration for the dual-RGB two-arm Transport experiments.

| Component | Path |
|---|---|
| Visual Diffusion Policy | [`config/dp.yaml`](config/dp.yaml) |
| Visual DSRL-NA | [`config/dsrl.yaml`](config/dsrl.yaml) |
| Robomimic environment | [`config/env.json`](config/env.json) |
| Shared training pipeline | [`../shared/lift_transport_pipeline/source`](../shared/lift_transport_pipeline/source) |

Transport uses two shoulder-camera RGB views, 18D two-arm proprioception, a 14D action, and an eight-step action chunk. This visual DSRL-NA experiment is separate from the earlier low-dimensional DSRL-SAC reproduction.
