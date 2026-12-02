# Item 14 figures, 2 Dec 2026

`scripts/make_figures.py` from main (025d9e1), run four times. Standard deviations here use the script's population formula (ddof 0), so they are smaller than the sample standard deviations in PR #37.

| Folder | Evaluations used | Links at test |
|---|---|---|
| `item13_realistic` | Item 13 tests (PR #37), 80 episodes, all 30 Dreamer models, with world-model graph F1 | realistic |
| `item13_perfect` | Same tests | perfect |
| `returns_256` | 256-episode tests: #33 (AM 4 robots), TKBH rows of `priority1_runs.csv` on branch `priority1-results` (#32), #36 (8 robots). Return and collisions only | perfect |

PDF versions are gitignored. Rerunning the script writes them next to the PNG files. The learning curves are the same in both `item13_*` folders.

All folders: learning curves from W&B (30 Dreamer runs, `uowaterloo-wmmal/co-imaginer`, refreshed 2 Dec). IPPO rows use the 3M-frame runs and 200 test episodes. IPPO has no W&B curve, so it is missing from the learning curves.

## Frozen with perfect links, 4 robots, seed 0
Two checkpoints carry this label.

| Run | Test | Return | Collisions per robot |
|---|---|---|---|
| AM, v0.0.1, W&B `codreamer_vmas_discovery_n4_s0` | #33, 256 episodes | 1.47 | 27.3 |
| TKBH, 24 Nov release, W&B `..._n4_s0_tkbh` | #32, 256 episodes | 2.24 | 2.58 |
| AM, v0.0.1 | item 13, 80 episodes | 1.33 | 24.4 |
| TKBH, 24 Nov release | item 13, 80 episodes | 2.01 | 2.24 |

Both tests agree, so the gap is between checkpoints, not test noise.

Team decision, 2 Dec 2026 (Aswin): seed 0 is the mean of the two checkpoints. Every output here applies it:
- Results tables: seed 0 return, collisions and graph F1 are the mean of the two tests above. Seeds 0, 1 and 2 are then averaged as usual.
- Learning curves: the seed 0 curve is the step-by-step mean of the two W&B runs (same 992 logged steps).
- Cost table: seed 0 training hours and GPU memory are the mean of the two runs, an RTX 4060 (2.16 h) and an RTX 5060 Ti (7.74 h).

Frozen-perfect 4-robot mean over seeds 0 to 2:

| Table | Return |
|---|---|
| `returns_256`, perfect links | 2.11 ± 0.57 |
| `item13_realistic` | 2.14 ± 0.57 |
| `item13_perfect` | 2.13 ± 0.63 |
