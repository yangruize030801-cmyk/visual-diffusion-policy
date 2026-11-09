# Lift

Task-specific configuration for the dual-RGB Lift experiments.

| Component | Path |
|---|---|
| Visual Diffusion Policy | [`config/dp.yaml`](config/dp.yaml) |
| Visual DSRL-NA | [`config/dsrl.yaml`](config/dsrl.yaml) |
| Robomimic environment | [`config/env.json`](config/env.json) |
| Shared training pipeline | [`../shared/lift_transport_pipeline/source`](../shared/lift_transport_pipeline/source) |

Lift uses two `96 x 96` RGB views, 9D robot proprioception, a 7D action, and a four-step action chunk.
