# Visual DSRL-NA Can pilot

This bundle implements true DSRL-NA around the frozen clean dual-RGB Can DP.

The simulator produces two RGB views plus 9-D robot proprioception. The frozen
visual encoder converts that observation to a 265-D vector once per environment
step. SB3 replay stores only that vector. The DSRL actor outputs a complete
`[4, 7]` diffusion-noise tensor; the frozen DP decodes it to a physical action
chunk. `Q_A(z, a)` and `Q_W(z, w)` remain the upstream DSRL-NA critics.

The launcher first runs parity, environment, replay, update, and save/restore
gates. Training starts only if every gate passes.
