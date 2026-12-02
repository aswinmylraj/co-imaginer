# Priority 1 Results: VMAS Discovery, 4 Robots

TKBH, 30 Nov 2026, updated 2 Dec. TKBH's runs on an RTX 5060 Ti. AM's runs and tests come from #33. Every run is in `priority1_runs.csv`, and its full test output is in `eval/`.

## Return at the 25K simulation-step budget

Dreamer methods train for 100,000 robot steps, which equals 25,000 simulation steps with 4 robots. Each Dreamer run is tested on 256 episodes with the deterministic policy. IPPO is tested on 200 episodes. The table gives mean and standard deviation over 3 seeds.

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| IPPO, 24K frames | 0.72 | 0.29 | 0.72 | 0.58 ± 0.24 |
| IDreamer | 2.43 | 0.66 | 2.60 | 1.90 ± 1.08 |
| CoDreamer, frozen, perfect links | 1.86 | 1.57 | 2.90 | 2.11 ± 0.70 |
| CoDreamer, rebuilt, perfect links | AM, #33 | AM, #33 | AM, #33 | AM, #33 |
| CoDreamer, frozen, realistic links | 1.99 | 2.28 | 1.08 | 1.78 ± 0.63 |
| CoDreamer, rebuilt, realistic links | 1.39 | 2.22 | 1.96 | 1.86 ± 0.42 |
| IPPO, 3M frames (reference) | 2.14 | 1.64 | 2.47 | 2.08 ± 0.42 |

A random policy scores between 0.08 and 0.13.

## Notes

- **Rebuilt with perfect links:** AM trained and tested seeds 0 to 2. AM's results are in #33 and not repeated here.
- **Seed 0, frozen with perfect links:** the team decided on 2 December to report the mean of two checkpoints, AM's (v0.0.1, 1.47) and TKBH's (24 Nov, 2.24). The value 1.86 pools their 512 test episodes (`eval/codreamer_frozen_perfect_n4_s0_mean.json`). TKBH's run used no torch.compile, sparse GATv2 and a 500K replay buffer, and took 7.7 hours. AM's run had 27.3 collisions per robot against 2.6 for TKBH's. Item 13 uses the same mean.
- **IPPO budget:** 24,000 frames, which is 4 batches of 6,000. BenchMARL rounds the frame count up to whole batches, so the earlier 25,000-frame setting actually collected 30,000 frames. The 3M-frame runs show what IPPO reaches with 120 times more data.
- **Realistic links:** trained from PR #29 at commit 6e894c2. AM rebased that commit as 9bdfa08 with identical code. The settings are k = 2, path-loss exponent 2 and fade 2 dB, with the k-nearest receive cap from the proposal.
- **Wall-clock:** do not compare these values across runs. The machine load changed between runs: the frozen perfect-link seeds 1 and 2 ran at 12 steps per second in the evening, and the realistic runs at 20 steps per second overnight. IDreamer seeds 0 and 1 and CoDreamer seed 0 ran without torch.compile. For cost, use a benchmark run under the same conditions, for example 9.75 steps per second for frozen perfect links against 8.70 for frozen realistic links.
- **Not in this file:** graph F1 at 15, 30 and 50 imagined steps, the realistic-link deployment test, reward-prediction error and peak GPU memory. These come from item 13.
- **W&B:** a second run with the same ID wrote into `codreamer_vmas_discovery_n4_s1` on 30 Nov, which AM's PR #31 prevents. That run is tagged `overwritten`. The original run was re-uploaded from the local log as `codreamer_vmas_discovery_n4_s1_tkbh`.
