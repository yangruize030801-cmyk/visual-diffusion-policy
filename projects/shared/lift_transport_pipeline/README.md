# Lift and Transport visual experiment

Input: 200 official robomimic proficient-human demonstrations per task, deterministic 180/20 trajectory split (seed 42). Image resolution 96 x 96. Policy state excludes object observations.

Lift: agentview + robot0_eye_in_hand; state 9, action 7, action chunk 4, episode limit 300.
Transport: shouldercamera0 + shouldercamera1; state 18, action 14, action chunk 8, episode limit 800.
Both use the Can/Square visual network architecture (512 x 3 MLP, dual view ViT features) and 2000 DP epochs.
Both extend with visual DSRL-NA for 125000 SB3 timesteps plus 1501 fresh prefill chunks, UTD 20, noise critic updates 10.
Transport is a visual DSRL-NA extension; it is distinct from the earlier official low-dimensional DSRL-SAC reproduction.

Order: Lift data, DP smoke, pipeline preflight, DP training, 200 DP evaluation episodes; Transport same; then Lift DSRL plus 200 evaluation episodes; Transport same.
All evaluation actions are decoded exactly once in the caller and passed physically through the environment wrapper. Ten evaluation workers each finish twenty episodes. Construction and reset seeds are controlled; the final paired audit compares all 200 initial state hashes.
DP checkpoints include separate atomic optimizer, scheduler and RNG resume state. DSRL saves model, replay and RNG snapshots every 5000 steps and at the end.

Session: tmux lift-transport-visual
Progress: QUEUE_STATUS.json and per-task logs/*.log
DP progress: TASK/runs/dp/STATUS.json
DSRL progress: TASK/runs/dsrl/STATUS.json
Formal results: TASK/eval/visual_dp_result.json and visual_dsrl_result.json
Completion requires TASK/COMPLETED.json and top-level COMPLETED.json after artifact and paired evaluation audits.
A session, process or status heartbeat alone does not establish completion.
If a phase fails, QUEUE_STATUS.json and FAILED.json identify it. Inspect before restarting. DP can resume its TRAIN_STATE.pt; partial rendering and nonempty DSRL runs stop for inspection.
Outputs are pending the user's retention decision after the requested batch completes.
