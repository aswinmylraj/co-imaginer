# Item 13 evaluation: realistic-link deployment test and graph F1

PLAN item 13. All 30 Dreamer models (5 methods, 3 seeds, 4 and 8 robots) were tested on the RTX 2070 SUPER on 1 and 2 December 2026. Each model was tested twice, with realistic links and with perfect links at test time.

## Setup
- Code: `scripts/evaluate.py` from main plus #29 (realistic links, k = 2), commit 3b443c4 on a local branch.
- Command: `uv run python scripts/evaluate.py <run> --links {realistic,perfect}` with its defaults: 16 worlds, 505 steps (80 episodes), test seed 1000, horizons 15, 30 and 50, window stride 5.
- Models: release assets v0.0.1 (AM, 4 robots), v0.0.3 (TKBH, 4 robots), v0.0.2 (8 robots) and `trained-models-2026-11-24` (IDreamer 4 robots s0). Every checkpoint matched the release `SHA256SUMS`.
- 4 robots, frozen with perfect links, seed 0 is the mean of two checkpoints, the v0.0.1 model and the 24 Nov model from `trained-codreamer-2026-11-24`, as the team decided on 2 December. See below.
- Values are mean ± standard deviation over seeds 0, 1 and 2. Collisions are per robot per episode.
- Cost: about 50 s per 4-robot test and 100 s per 8-robot test. Peak GPU memory 0.8 GB with 4 robots and 1.8 GB with 8 robots.

These tests use 80 episodes, while #33, #32 and #36 use 256 episodes on 64 worlds. Returns are comparable within this folder, not across those tables.

## Results
### 4 robots, realistic links at test time

| Method | Return | Collisions per robot | World-model graph F1 at 15 | at 30 | at 50 | Constant-position F1 at 15 |
|---|---|---|---|---|---|---|
| IDreamer | 1.80 ± 0.98 | 12.99 ± 18.37 | 0.80 ± 0.04 | 0.75 ± 0.06 | 0.70 ± 0.10 | 0.67 ± 0.09 |
| Frozen, perfect | 2.14 ± 0.70 | 6.20 ± 6.08 | 0.84 ± 0.01 | 0.81 ± 0.02 | 0.78 ± 0.06 | 0.71 ± 0.02 |
| Rebuilt, perfect | 3.00 ± 0.67 | 5.95 ± 2.83 | 0.85 ± 0.03 | 0.82 ± 0.04 | 0.80 ± 0.03 | 0.78 ± 0.03 |
| Frozen, realistic | 1.87 ± 0.65 | 3.10 ± 1.72 | 0.80 ± 0.04 | 0.77 ± 0.05 | 0.74 ± 0.05 | 0.66 ± 0.05 |
| Rebuilt, realistic | 1.79 ± 0.31 | 2.78 ± 1.49 | 0.83 ± 0.03 | 0.79 ± 0.04 | 0.76 ± 0.04 | 0.69 ± 0.04 |

### 4 robots, perfect links at test time

| Method | Return | Collisions per robot | World-model graph F1 at 15 | at 30 | at 50 | Constant-position F1 at 15 |
|---|---|---|---|---|---|---|
| IDreamer | 1.80 ± 0.98 | 12.99 ± 18.37 | 0.80 ± 0.04 | 0.75 ± 0.06 | 0.70 ± 0.10 | 0.67 ± 0.09 |
| Frozen, perfect | 2.13 ± 0.77 | 6.23 ± 6.20 | 0.83 ± 0.03 | 0.79 ± 0.03 | 0.76 ± 0.05 | 0.70 ± 0.03 |
| Rebuilt, perfect | 2.80 ± 0.66 | 6.23 ± 3.17 | 0.86 ± 0.04 | 0.83 ± 0.04 | 0.82 ± 0.03 | 0.76 ± 0.05 |
| Frozen, realistic | 1.99 ± 0.53 | 2.85 ± 1.30 | 0.80 ± 0.02 | 0.78 ± 0.03 | 0.75 ± 0.03 | 0.64 ± 0.03 |
| Rebuilt, realistic | 1.83 ± 0.51 | 2.81 ± 1.77 | 0.84 ± 0.03 | 0.79 ± 0.04 | 0.76 ± 0.02 | 0.71 ± 0.03 |

### 8 robots, realistic links at test time

| Method | Return | Collisions per robot | World-model graph F1 at 15 | at 30 | at 50 | Constant-position F1 at 15 |
|---|---|---|---|---|---|---|
| IDreamer | 3.94 ± 0.38 | 10.50 ± 8.06 | 0.78 ± 0.01 | 0.75 ± 0.02 | 0.73 ± 0.04 | 0.71 ± 0.00 |
| Frozen, perfect | 2.69 ± 0.42 | 18.54 ± 20.06 | 0.83 ± 0.05 | 0.80 ± 0.07 | 0.77 ± 0.09 | 0.70 ± 0.08 |
| Rebuilt, perfect | 3.26 ± 1.61 | 15.31 ± 6.05 | 0.85 ± 0.02 | 0.83 ± 0.02 | 0.81 ± 0.03 | 0.80 ± 0.01 |
| Frozen, realistic | 4.70 ± 1.18 | 7.15 ± 2.11 | 0.82 ± 0.03 | 0.79 ± 0.03 | 0.75 ± 0.03 | 0.75 ± 0.01 |
| Rebuilt, realistic | 4.55 ± 0.79 | 7.79 ± 3.99 | 0.82 ± 0.02 | 0.78 ± 0.03 | 0.75 ± 0.03 | 0.70 ± 0.06 |

### 8 robots, perfect links at test time

| Method | Return | Collisions per robot | World-model graph F1 at 15 | at 30 | at 50 | Constant-position F1 at 15 |
|---|---|---|---|---|---|---|
| IDreamer | 3.94 ± 0.38 | 10.50 ± 8.06 | 0.78 ± 0.01 | 0.75 ± 0.02 | 0.73 ± 0.04 | 0.71 ± 0.00 |
| Frozen, perfect | 3.21 ± 0.48 | 16.52 ± 16.88 | 0.81 ± 0.06 | 0.78 ± 0.08 | 0.75 ± 0.10 | 0.67 ± 0.11 |
| Rebuilt, perfect | 3.06 ± 1.51 | 10.42 ± 0.68 | 0.84 ± 0.02 | 0.81 ± 0.02 | 0.80 ± 0.01 | 0.78 ± 0.02 |
| Frozen, realistic | 4.59 ± 1.06 | 6.74 ± 2.93 | 0.82 ± 0.03 | 0.78 ± 0.03 | 0.75 ± 0.03 | 0.74 ± 0.01 |
| Rebuilt, realistic | 4.48 ± 0.87 | 7.94 ± 4.61 | 0.82 ± 0.03 | 0.78 ± 0.03 | 0.75 ± 0.04 | 0.70 ± 0.07 |

## Frozen, perfect links, 4 robots, seed 0
Two different models carry this label. #33 reports 1.48 for the v0.0.1 model and #32 reports 2.24 for the 24 Nov model. This test reproduces the gap, so the two numbers come from two different checkpoints, not from test noise.

| Model | Test links | Return | Collisions per robot |
|---|---|---|---|
| v0.0.1 (AM) | perfect | 1.33 | 24.41 |
| v0.0.1 (AM) | realistic | 1.76 | 24.46 |
| 24 Nov (`codreamer_n4_s0`) | perfect | 2.01 | 2.24 |
| 24 Nov (`codreamer_n4_s0`) | realistic | 1.89 | 1.89 |


The v0.0.1 model's collision count is 7 to 12 times that of seeds 1 and 2 of the same method. The team decided on 2 December to report seed 0 as the mean of the two checkpoints, so the tables above use that mean for every metric: return 1.82 under realistic links and 1.67 under perfect links. The 256-episode mean for seed 0 is 1.86, from 1.47 and 2.24.

## Files
`eval/<model>_<links>.json` holds the full output of each test, including reward-prediction error, position error and imagined steps per second.
