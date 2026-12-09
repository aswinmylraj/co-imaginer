# Results: VMAS Discovery

## Score

$$S = \bar{R} - w_1 \bar{K}$$

- $S$: score
- $\bar{R}$: mean return
- $\bar{K}$: mean collisions
- $w_1$: collision weight, 0 because Discovery trains without a collision penalty, so $S = \bar{R}$

## Return

$$R = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{T} r_{i,t}, \qquad r_{i,t} = \frac{c}{2} \sum_{k \in \mathcal{M}_t} n_{k,t}$$

- $R$: return of one episode
- $N$: robots
- $T$: steps per episode, 100
- $r_{i,t}$: reward of robot $i$ at step $t$, shared by all robots
- $c$: covering coefficient, 1
- $\mathcal{M}_t$: targets covered at step $t$, where a target is covered when at least 2 robots are within 0.25 m of it
- $n_{k,t}$: robots within 0.25 m of target $k$ at step $t$, so a target covered by exactly 2 robots adds $c$

## Collisions

$$K = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{T} \sum_{j \neq i} \mathbb{1}\left[d_{ij,t} < \varepsilon\right]$$

- $K$: collisions of one episode
- $d_{ij,t}$: gap between the surfaces of robots $i$ and $j$ at step $t$
- $\varepsilon$: contact distance, 0.005 m
- $\mathbb{1}[\cdot]$: 1 if true, else 0

## Averaging

$$\bar{R} = \frac{1}{E} \sum_{e=1}^{E} R_e, \qquad \bar{K} = \frac{1}{E} \sum_{e=1}^{E} K_e$$

- $E$: test episodes, 256
- $R_e, K_e$: return and collisions of episode $e$

Tables give mean ± standard deviation of $\bar{R}$, $\bar{K}$ and $S$ over 3 seeds.

## Prior work

| Method | Robots | Graph | Links | k | Test links | Return | Collisions | Score |
|---|---|---|---|---|---|---|---|---|
| IDreamer | 8 | none | none | none | none | 3.90 ± 0.23 | 10.7 ± 8.2 | 3.90 ± 0.23 |
| CoDreamer | 8 | frozen | perfect | all | perfect | 2.94 ± 0.54 | 16.5 ± 17.1 | 2.94 ± 0.54 |
| CoDreamer | 8 | frozen | perfect | all | realistic | 2.89 ± 0.35 | 16.7 ± 16.6 | 2.89 ± 0.35 |

The realistic test uses Gaussian path loss with 3.6 dB shadowing and no receive cap.

## PPO baselines

| Method | Robots | Robot steps | Return | Collisions | Score |
|---|---|---|---|---|---|
| IPPO | 8 | 192K | 0.92 ± 0.34 | 2.0 ± 1.8 | 0.92 ± 0.34 |
| MAPPO | 8 | 192K | 1.07 ± 0.47 | 2.9 ± 2.1 | 1.07 ± 0.47 |
| IPPO | 8 | 24M | 4.66 ± 0.68 | 4.6 ± 0.8 | 4.66 ± 0.68 |
| MAPPO | 8 | 24M | 6.15 ± 0.82 | 3.7 ± 0.5 | 6.15 ± 0.82 |

Dreamer methods train on 100K robot steps. PPO robot steps are BenchMARL frames times robots: 24K and 3M frames. PPO uses BenchMARL 1.5.2 defaults and is tested through the same pipeline as the Dreamer methods (`baselines/ppo_vmas.py`).

## Ours

| Robots | Graph | Links | k | Chooser | Test links | Return | Collisions | Score |
|---|---|---|---|---|---|---|---|---|
| 8 | rebuilt | perfect | all | none | perfect | 3.19 ± 1.35 | 10.8 ± 0.3 | 3.19 ± 1.35 |
| 8 | frozen | realistic | 2 | nearest | realistic | 4.93 ± 0.96 | 9.6 ± 2.0 | 4.93 ± 0.96 |
| 8 | rebuilt | realistic | 1 | nearest | realistic | 3.97 ± 1.07 | 6.6 ± 0.8 | 3.97 ± 1.07 |
| 8 | rebuilt | realistic | 2 | nearest | realistic | 4.42 ± 1.35 | 6.5 ± 2.5 | 4.42 ± 1.35 |
| 8 | rebuilt | realistic | 4 | nearest | realistic | 3.48 ± 0.32 | 10.2 ± 5.3 | 3.48 ± 0.32 |
| 8 | rebuilt | realistic | all | none | realistic | 3.68 ± 0.88 | 15.8 ± 5.8 | 3.68 ± 0.88 |
| 8 | rebuilt | realistic | 2 | learned | realistic | 4.24 ± 1.01 | 4.4 ± 0.7 | 4.24 ± 1.01 |

The rebuilt perfect-link row is a v0.0.2 model (commit fa6751c) tested on 30 Nov. The other rows were trained at b8a30d8 and tested on 3 Dec.

## Diagnostics

$$F1_h = \frac{2\,TP_h}{2\,TP_h + FP_h + FN_h}$$

- $F1_h$: graph F1 at $h$ imagined steps
- $h$: imagined steps, 15, 30 or 50
- $TP_h, FP_h, FN_h$: links predicted correctly, predicted but absent, and missed, where a link exists when two robots are within $C = 0.5$ m
- Graph F1 uses positions the world model predicts. Frozen F1 keeps the links from the first step.

$$e^{r}_h = \frac{1}{W N} \sum_{w=1}^{W} \sum_{i=1}^{N} \left| \hat{r}_{i,h} - r_{i,h} \right|, \qquad e^{p}_h = \frac{1}{W N} \sum_{w=1}^{W} \sum_{i=1}^{N} \left\| \hat{p}_{i,h} - p_{i,h} \right\|$$

- $e^{r}_h, e^{p}_h$: reward error and position error at $h$ imagined steps
- $W$: imagination windows tested
- $\hat{r}, r$: predicted and true reward
- $\hat{p}, p$: predicted and true position, in m

### Prior work

| Method | Test links | F1 15 | F1 30 | F1 50 | Frozen F1 | Reward error | Position error |
|---|---|---|---|---|---|---|---|
| IDreamer | none | 0.80 | 0.75 | 0.73 | 0.71 | 0.11 | 0.18 |
| CoDreamer | perfect | 0.82 | 0.79 | 0.76 | 0.67 | 0.07 | 0.17 |
| CoDreamer | realistic | 0.83 | 0.79 | 0.75 | 0.69 | 0.07 | 0.17 |

### Ours

| Graph | Links | k | Chooser | F1 15 | F1 30 | F1 50 | Frozen F1 | Reward error | Position error |
|---|---|---|---|---|---|---|---|---|---|
| rebuilt | perfect | all | none | 0.84 | 0.82 | 0.81 | 0.79 | 0.09 | 0.17 |
| frozen | realistic | 2 | nearest | 0.86 | 0.83 | 0.82 | 0.76 | 0.10 | 0.16 |
| rebuilt | realistic | 1 | nearest | 0.83 | 0.79 | 0.76 | 0.72 | 0.10 | 0.15 |
| rebuilt | realistic | 2 | nearest | 0.84 | 0.79 | 0.76 | 0.76 | 0.11 | 0.16 |
| rebuilt | realistic | 4 | nearest | 0.83 | 0.79 | 0.77 | 0.71 | 0.10 | 0.15 |
| rebuilt | realistic | all | none | 0.84 | 0.81 | 0.79 | 0.71 | 0.08 | 0.16 |
| rebuilt | realistic | 2 | learned | 0.80 | 0.75 | 0.69 | 0.70 | 0.09 | 0.17 |

Errors and F1 are at $h = 15$ unless the heading says otherwise. Values are means over 3 seeds.

## Cost

$$\text{Cost} = \frac{P \cdot H}{3}$$

- Cost: US dollars per training run
- $P$: RunPod price of the GPU, US dollars per hour
- $H$: training hours, with 3 runs sharing one GPU

Cost covers training time only. Pod setup and idle time are billed but not counted. The A5000 price of 0.27 comes from the one pod whose price was recorded (`runs/pods/pod_flock16_rebuilt_k2.json`).

### Prior work

| Method | GPU | Price | Hours | Cost |
|---|---|---|---|---|
| IDreamer | RTX 3090 | not recorded | 1.84 | not recorded |
| CoDreamer | RTX A4500 | not recorded | 4.55 | not recorded |

These hours are 100,000 steps divided by the measured steps per second, not measured pod time. The A5000 hours below are measured pod time.

### Ours

| Graph | Links | k | Chooser | GPU | Price | Hours | Cost |
|---|---|---|---|---|---|---|---|
| rebuilt | perfect | all | none | RTX 3090 | not recorded | 4.03 | not recorded |
| frozen | realistic | 2 | nearest | RTX A5000 | 0.27 | 3.46 | 0.31 |
| rebuilt | realistic | 1 | nearest | RTX A5000 | 0.27 | 3.50 | 0.31 |
| rebuilt | realistic | 2 | nearest | RTX A5000 | 0.27 | 3.62 | 0.33 |
| rebuilt | realistic | 4 | nearest | RTX A5000 | 0.27 | 3.74 | 0.34 |
| rebuilt | realistic | all | none | RTX A5000 | 0.27 | 3.61 | 0.32 |
| rebuilt | realistic | 2 | learned | RTX A5000 | 0.27 | 4.84 | 0.44 |

The v0.0.2 batch cost $4.41 for 15 runs, about $0.29 per run, but its price per GPU was not recorded per method.

# Results: VMAS Flocking with moving obstacles

## Score

$$S = \bar{R} - w_1 \bar{K}$$

- $S$: score
- $\bar{R}$: mean return
- $\bar{K}$: mean collisions
- $w_1$: collision weight, 0 because the return already contains the collision penalty, so $S = \bar{R}$

## Return

$$R = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{T} r_{i,t}, \qquad r_{i,t} = \left( \Phi_{i,t-1} - \Phi_{i,t} \right) + \beta \left( K^{rr}_{i,t} + K^{ro}_{i,t} \right)$$

$$\Phi_{i,t} = \alpha \, \frac{1}{N-1} \sum_{j \neq i} \left( \lVert p_{i,t} - p_{j,t} \rVert - d^{*} \right)^{2}$$

- $R$: return of one episode
- $N$: robots, 16
- $T$: steps per episode, 100
- $r_{i,t}$: reward of robot $i$ at step $t$, not shared
- $\Phi_{i,t}$: spacing error of robot $i$, so the reward is positive when spacing improves
- $\alpha$: spacing factor, 1
- $d^{*}$: desired distance between robots, 0.1 m
- $p_{i,t}$: position of robot $i$ at step $t$
- $\beta$: collision penalty, $-0.1$
- $K^{rr}_{i,t}$: robots touching robot $i$ at step $t$
- $K^{ro}_{i,t}$: obstacles touching robot $i$ at step $t$, where touching means a gap of 0.005 m or less. The collision count $K$ uses a gap under 0.005 m.

## Collisions

$$K = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{T} K^{rr}_{i,t}$$

- $K$: robot-robot collisions of one episode. Obstacle contacts are in the return but not in this count.

## Averaging

$$\bar{R} = \frac{1}{E} \sum_{e=1}^{E} R_e, \qquad \bar{K} = \frac{1}{E} \sum_{e=1}^{E} K_e$$

- $E$: test episodes, 256
- $R_e, K_e$: return and collisions of episode $e$

Tables give mean ± standard deviation over 3 seeds. A random policy scores $-0.59$ with 2.6 collisions (`runs/eval_flock16_random.jsonl`, 3 policy seeds).

## Prior work

| Method | Robots | Graph | Links | k | Test links | Return | Collisions | Score |
|---|---|---|---|---|---|---|---|---|
| IDreamer | 16 | none | none | none | none | -1.99 ± 0.66 | 28.3 ± 6.7 | -1.99 ± 0.66 |
| CoDreamer | 16 | frozen | perfect | all | perfect | -0.84 ± 0.54 | 14.6 ± 5.1 | -0.84 ± 0.54 |
| CoDreamer | 16 | frozen | perfect | all | realistic | -0.79 ± 0.53 | 14.4 ± 5.4 | -0.79 ± 0.53 |

The realistic test uses Gaussian path loss with 3.6 dB shadowing and no receive cap. The perfect-link test ran on CPU because it needs more than the 8 GB of an RTX 4060.

## PPO baselines

| Method | Robots | Robot steps | Return | Collisions | Score |
|---|---|---|---|---|---|
| IPPO | 16 | 384K | -8.92 ± 0.45 | 98.8 ± 4.5 | -8.92 ± 0.45 |
| MAPPO | 16 | 384K | -9.02 ± 0.63 | 99.7 ± 6.4 | -9.02 ± 0.63 |
| IPPO | 16 | 16M | -2.90 ± 0.32 | 37.7 ± 3.6 | -2.90 ± 0.32 |
| MAPPO | 16 | 16M | -2.39 ± 0.26 | 33.2 ± 2.5 | -2.39 ± 0.26 |

Dreamer methods train on 100K robot steps. PPO robot steps are BenchMARL frames times robots: 24K and 1M frames. MAPPO at 1M frames uses a plain Gaussian policy (`--no-should-use-tanh-normal`), because the default tanh policy diverged to NaN in 2 of 3 seeds: its log-probability overflows once the actor's mean passes 7.25. IPPO and the 24K MAPPO rows use the default tanh policy.

## Ours

| Robots | Graph | Links | k | Chooser | Test links | Return | Collisions | Score |
|---|---|---|---|---|---|---|---|---|
| 16 | frozen | realistic | 2 | nearest | realistic | -0.98 ± 0.22 | 17.0 ± 2.1 | -0.98 ± 0.22 |
| 16 | rebuilt | realistic | 1 | nearest | realistic | -1.36 ± 0.30 | 19.0 ± 7.1 | -1.36 ± 0.30 |
| 16 | rebuilt | realistic | 2 | nearest | realistic | -1.14 ± 0.57 | 17.0 ± 7.3 | -1.14 ± 0.57 |
| 16 | rebuilt | realistic | 4 | nearest | realistic | -1.17 ± 0.90 | 19.9 ± 10.2 | -1.17 ± 0.90 |
| 16 | rebuilt | realistic | all | none | realistic | -0.27 ± 0.29 | 7.9 ± 0.5 | -0.27 ± 0.29 |
| 16 | rebuilt | realistic | 2 | learned | realistic | -0.34 ± 0.21 | 9.4 ± 2.4 | -0.34 ± 0.21 |

## Diagnostics

Same formulas as Discovery.

### Prior work

| Method | Test links | F1 15 | F1 30 | F1 50 | Frozen F1 | Reward error | Position error |
|---|---|---|---|---|---|---|---|
| IDreamer | none | 0.81 | 0.76 | 0.70 | 0.75 | 0.03 | 0.18 |
| CoDreamer | perfect | 0.81 | 0.77 | 0.74 | 0.75 | 0.02 | 0.15 |
| CoDreamer | realistic | 0.82 | 0.79 | 0.76 | 0.75 | 0.02 | 0.15 |

### Ours

| Graph | Links | k | Chooser | F1 15 | F1 30 | F1 50 | Frozen F1 | Reward error | Position error |
|---|---|---|---|---|---|---|---|---|---|
| frozen | realistic | 2 | nearest | 0.82 | 0.77 | 0.73 | 0.74 | 0.03 | 0.16 |
| rebuilt | realistic | 1 | nearest | 0.81 | 0.76 | 0.72 | 0.81 | 0.02 | 0.17 |
| rebuilt | realistic | 2 | nearest | 0.82 | 0.78 | 0.75 | 0.79 | 0.03 | 0.16 |
| rebuilt | realistic | 4 | nearest | 0.82 | 0.78 | 0.77 | 0.80 | 0.02 | 0.16 |
| rebuilt | realistic | all | none | 0.80 | 0.76 | 0.72 | 0.77 | 0.02 | 0.17 |
| rebuilt | realistic | 2 | learned | 0.80 | 0.75 | 0.70 | 0.76 | 0.02 | 0.16 |

## Cost

Same formula as Discovery.

### Prior work

| Method | GPU | Price | Hours | Cost |
|---|---|---|---|---|
| IDreamer | RTX 4090 | 0.89 | 0.64 | 0.57 |
| CoDreamer | RTX 4090, one seed on L40S at 1.09 | 0.89 | 1.06 | 1.02 |

Each baseline seed trained alone on one GPU, so its cost is $P \cdot H$ without the division by 3. Prices are RunPod's hourly rates at launch. Hours run from the first logged step to the last and are not comparable with the shared A5000 runs below.

### Ours

| Graph | Links | k | Chooser | GPU | Price | Hours | Cost |
|---|---|---|---|---|---|---|---|
| frozen | realistic | 2 | nearest | RTX A5000 | 0.27 | 4.14 | 0.37 |
| rebuilt | realistic | 1 | nearest | RTX A5000 | 0.27 | 4.02 | 0.36 |
| rebuilt | realistic | 2 | nearest | RTX A5000 | 0.27 | 4.30 | 0.39 |
| rebuilt | realistic | 4 | nearest | RTX A5000 | 0.27 | 4.34 | 0.39 |
| rebuilt | realistic | all | none | RTX A5000 | 0.27 | 4.69 | 0.42 |
| rebuilt | realistic | 2 | learned | RTX A5000 | 0.27 | 5.72 | 0.51 |


# Speed and inference on one GPU

All rows ran one at a time on one RunPod RTX A5000 (24 GB, driver 595.112.07) on 6 Dec, at commit 1ea1a0e, seed 0 of each method. Dreamer checkpoints are the ones in the tables above. IPPO and MAPPO are the 24M and 16M robot-step runs, MAPPO Flocking with the Gaussian policy.

$$\text{IPS} = \frac{W N (H - 1)}{t}$$

- IPS: imagined steps per second
- $W$: imagination windows, 2,624 from 64 worlds over 405 steps
- $N$: robots
- $H$: imagined steps per window, 50. Step 1 is a warm-up and is not timed.
- $t$: seconds for steps 2 to $H$, with the GPU synchronized before and after

Inference time is one policy call for one world of $N$ robots, from observation to action, with the GPU synchronized before and after and the simulator excluded. The first 10 calls are a warm-up. The median and 95th percentile come from the other 395 calls. Dreamer methods run the encoder, one RSSM step with messages and the actor. IPPO and MAPPO run the actor network.

Peak GPU memory is not reported here. The evaluation holds every imagination window at once, so its peak measures the test harness, not the model.

## Discovery, 8 robots

| Method | Imagined steps per second | Inference median (ms) | Inference p95 (ms) |
|---|---|---|---|
| IDreamer | 506K | 3.88 | 4.52 |
| CoDreamer | 369K | 5.86 | 7.08 |
| Ours, rebuilt, perfect, all senders | 360K | 6.28 | 7.34 |
| Ours, frozen, realistic, k = 2, nearest | 385K | 7.12 | 8.58 |
| Ours, rebuilt, realistic, k = 1, nearest | 381K | 6.80 | 7.96 |
| Ours, rebuilt, realistic, k = 2, nearest | 373K | 7.14 | 8.25 |
| Ours, rebuilt, realistic, k = 4, nearest | 361K | 7.24 | 8.97 |
| Ours, rebuilt, realistic, all senders | 345K | 6.58 | 7.05 |
| Ours, rebuilt, realistic, k = 2, learned | 375K | 7.51 | 7.91 |
| IPPO | none | 1.54 | 1.64 |
| MAPPO | none | 1.48 | 1.58 |

## Flocking with moving obstacles, 16 robots

| Method | Imagined steps per second | Inference median (ms) | Inference p95 (ms) |
|---|---|---|---|
| IDreamer | 518K | 3.82 | 4.08 |
| CoDreamer | 344K | 6.12 | 6.63 |
| Ours, frozen, realistic, k = 2, nearest | 396K | 6.71 | 7.27 |
| Ours, rebuilt, realistic, k = 1, nearest | 385K | 6.80 | 7.35 |
| Ours, rebuilt, realistic, k = 2, nearest | 379K | 6.88 | 7.52 |
| Ours, rebuilt, realistic, k = 4, nearest | 365K | 6.72 | 7.30 |
| Ours, rebuilt, realistic, all senders | 305K | 6.50 | 7.53 |
| Ours, rebuilt, realistic, k = 2, learned | 380K | 7.75 | 9.08 |
| IPPO | none | 1.61 | 1.87 |
| MAPPO | none | 1.08 | 1.37 |

Each row is one seed and one timing run. Run-to-run timing noise was not measured, so a difference of a few percent between two rows is not evidence that one method is faster.
