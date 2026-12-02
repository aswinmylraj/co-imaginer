# Priority 2 results: 8 robots

AM, 30 Nov 2026. VMAS Discovery with 8 robots, 3 seeds per method. Dreamer methods train for 100,000 robot steps, which equals 12,500 simulation steps with 8 robots, the same `env.steps` as Priority 1. Models are in release v0.0.2.

## Return
Dreamer runs are tested with `scripts/evaluate.py` on 256 episodes (64 worlds, 4 episodes each) with the deterministic policy, under the links they trained with. IPPO is tested by `baselines/ippo_discovery.py` on 200 episodes. Values are mean ± sample standard deviation over 3 seeds. A random policy scores 0.39 to 0.53.

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| IPPO, 24K frames | 1.39 | 1.38 | 0.86 | 1.21 ± 0.31 |
| IPPO, 3M frames (reference) | 5.71 | 5.09 | 3.52 | 4.77 ± 1.13 |
| IDreamer | 4.14 | 3.68 | 3.88 | 3.90 ± 0.23 |
| CoDreamer, frozen, perfect | 2.46 | 3.53 | 2.81 | 2.94 ± 0.54 |
| CoDreamer, rebuilt, perfect | 4.61 | 3.02 | 1.94 | 3.19 ± 1.35 |
| CoDreamer, frozen, realistic | 6.06 | 3.84 | 4.47 | 4.79 ± 1.15 |
| CoDreamer, rebuilt, realistic | 4.45 | 3.75 | 5.60 | 4.60 ± 0.93 |

## Training cost
Each RunPod GPU trained the three seeds of one method at the same time. Steps per second are per run.

| Method | GPU | Steps per second | Peak GPU memory, 3 runs |
|---|---|---|---|
| IDreamer | RTX 3090 | 15.1 | 9.6 GB |
| CoDreamer, frozen, perfect | RTX A4500 | 6.1 | 13.6 GB |
| CoDreamer, rebuilt, perfect | RTX 3090 | 6.9 | 14.8 GB |
| CoDreamer, frozen, realistic | RTX A5000 | 9.1 | 11.7 GB |
| CoDreamer, rebuilt, realistic | RTX A4500 | 7.3 | 12.6 GB |

IPPO ran on the RTX 4060: 27 s per 24K-frame run and 39 min per 3M-frame run. All 15 Dreamer runs cost $4.41 on RunPod.

## Files
- `eval/`: one test output per run. Dreamer files also hold graph F1 at 15, 30 and 50 imagined steps.
- Code: IDreamer and perfect-link runs at fa6751c, realistic-link runs at 9bdfa08 (#29), IPPO at 8b73c9b (#34).
