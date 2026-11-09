# Visual DSRL-NA

This directory contains the shared visual DSRL-NA implementation used by the Can and Square task configurations.

The simulator produces two RGB views plus 9-D robot proprioception. The frozen
visual encoder converts that observation to a 265-D vector once per environment
step. SB3 replay stores only that vector. The DSRL actor outputs a complete
`[4, 7]` diffusion-noise tensor; the frozen DP decodes it to a physical action
chunk. `Q_A(z, a)` and `Q_W(z, w)` remain the upstream DSRL-NA critics.

The training launcher first runs parity, environment, replay, update, and save/restore gates. Training starts only if every gate passes.

Formal paired evaluation uses `eval_scripts/visual_paired_eval_200.py`. Both the random DP baseline noise and the DSRL-selected noise are decoded exactly once by the frozen Diffusion Policy. The decoded physical action is then forwarded through an environment wrapper configured with `action_input_mode="physical"`. The evaluator audits decode counts, worker-received action hashes, checkpoint hashes, and all 200 matched simulator initial states before writing a completion record.
