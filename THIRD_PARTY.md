# Third-party source provenance

The repository preserves research-project source snapshots and their upstream dependencies. The project-specific visual interfaces and behavior-distillation code should be distinguished from the original DSRL algorithm and third-party training infrastructure.

| Component | Upstream | Git revision recorded at export |
|---|---|---|
| DSRL | https://github.com/ajwagen/dsrl | `8d21b9cf55459f022c0e769bca1343edd9d30e5a` |
| DSRL's DPPO fork | https://github.com/ajwagen/dppo-dsrl | `86ce51834055c02f9013e60dd4c4275606d82df7` |
| DSRL's SB3 fork | https://github.com/ajwagen/stable-baselines3-dsrl | `10e5d311b5c42fe571ff3eeb72f622ca616a149d` |

These revisions identify the base Git checkouts. Local modifications and additional project files are captured by the per-file hashes in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json), so a base revision alone is not a complete description of the exported implementation.

Each experiment's `dppo/LICENSE`, `stable-baselines3/LICENSE`, and `stable-baselines3/NOTICE` are retained in place. The DSRL root checkout did not contain a separate license file at export; this repository does not assign it a new license or imply broader rights. The upstream README files retain their citation information.

The DPPO fork builds on https://github.com/irom-princeton/dppo, and the SB3 fork builds on https://github.com/DLR-RM/stable-baselines3. Runtime dependencies such as Robomimic, Robosuite and MuJoCo retain their own licenses and installation requirements. Separately installed vendor packages and their binary assets were not exported.
