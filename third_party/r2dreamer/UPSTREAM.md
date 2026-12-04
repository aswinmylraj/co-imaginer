# Upstream

- Source: https://github.com/NM512/r2dreamer (MIT, see `LICENSE`)
- Commit: becf3387a495e5291d2fc7af94763bebc2f9afef (2026-10-17)
- Paper: R2-Dreamer, Morihira et al., ICLR 2026, arXiv:2603.18202. We use its DreamerV3 path (`model.rep_loss=dreamer`).

## Files copied
Core training code and the DMC proprio and 12M configs only: `buffer.py`, `distributions.py`, `dreamer.py`, `networks.py`, `rssm.py`, `tools.py`, `train.py`, `trainer.py`, `envs/{__init__,dmc,parallel,wrappers}.py`, `optim/`, `configs/configs.yaml`, `configs/env/dmc_proprio.yaml`, `configs/model/{_base_,size12M}.yaml`.

## Local changes
- `tools.py`: `Logger` writes scalars to the W&B logger passed in, instead of TensorBoard. Images, videos, histograms and `log_hydra_config` are dropped.
- `tools.py`: `ConsoleLogHandle.close` closes both `Tee` streams before the log file. Upstream leaves them open, so at exit `io.IOBase.__del__` flushes them into the closed file and prints `ValueError: I/O operation on closed file`.
- `train.py`: creates the W&B logger (run ID `dreamerv3_<task>_s<seed>`, team `wandb_entity`, never resumes an existing run ID) and a `co_imaginer.run.Checkpointer`.
- `trainer.py`: saves agent and optimizer state through the checkpointer at each metrics log, every `checkpoint_minutes`.
- `envs/dmc.py`, `envs/__init__.py`: `should_render_image` turns off the 64x64 camera image. Upstream renders it every step even in proprio mode, which costs a GPU render context per env worker and 12 KB per buffer slot.
- `configs/env/dmc_proprio.yaml`: `should_render_image: False`.
- `envs/__init__.py`: a `vmas` suite builds `co_imaginer.vmas_agents.VmasAgents`, where each robot in each VMAS world is one batch row. This is IDreamer: one shared DreamerV3, no messages.
- `configs/env/vmas_discovery.yaml` (new): 4 robots, 4 worlds, 100-step episodes, Discovery settings matching BenchMARL (`shared_reward: True`).
- `train.py`: VMAS runs are named `idreamer_<task>_n<robots>_s<seed>`.
- `configs/configs.yaml`: default env `dmc_proprio`, adds `wandb_project`, `wandb_entity` and `checkpoint_minutes`.
- `configs/model/_base_.yaml`: default `rep_loss` is `dreamer`.
- `configs/configs.yaml`: `buffer.max_size` reads `env.buffer_size` and falls back to 5e5. `configs/env/vmas_discovery.yaml` sets 2e5, twice `env.steps`, because the step counter skips reset steps. A Discovery run never fills it, so sampling matches 5e5.
- CoDreamer (Toledo and Prorok, arXiv:2406.13600), off unless `model.comm.enabled=True`:
  - `configs/model/_base_.yaml`: `comm` block with `comm_range` 0.5, 4 heads, 256-wide messages, `n_agents` from the env.
  - `rssm.py`: one `co_imaginer.graph.GraphLayer` before the posterior network and one before the prior network. `RSSM.graph` builds the graph from positions.
  - `networks.py`: `MLPHead.forward` accepts and ignores a graph. `GraphMLPHead` adds one GATv2 layer before the MLP.
  - `dreamer.py`: reward, continue, actor and critic use `GraphMLPHead`. The decoder does not. Imagination keeps the starting graph for every step.
  - `buffer.py`: with `aligned`, replay samples whole worlds over one shared time window.
  - `configs/configs.yaml`: `buffer.aligned` and `buffer.n_agents` follow `model.comm`.
  - `train.py`: runs are named `codreamer_<task>_n<robots>_s<seed>`.
- Rebuilt graph (PLAN item 8), off unless `model.comm.graph_mode=rebuilt`:
  - `configs/model/_base_.yaml`: `comm.graph_mode` (`frozen` or `rebuilt`), a `position` head and `loss_scales.position`.
  - `networks.py`: `MLPHead` accepts the `symlog_mse` distribution.
  - `rssm.py`: `img_step_rebuilt` predicts positions from the new recurrent state and rebuilds the graph before the prior.
  - `dreamer.py`: position head trained on real positions, imagination rebuilds the graph at every step, `graph_f1` scores imagined graphs against real ones at steps 1 to 15.
  - `trainer.py`: logs `train/graph_f1/step_<k>` at every log step.
  - `train.py`: runs are named `codreamer_rebuilt_<task>_n<robots>_s<seed>`.
- Realistic links (PLAN item 9), off unless `model.comm.links=realistic`:
  - `configs/model/_base_.yaml`: `comm.links` (`perfect` or `realistic`), `comm.k_receive`, `comm.path_loss_exponent` and `comm.fade_db`.
  - `rssm.py`: `graph` builds sampled-drop graphs for real data and, with `imagined=True`, delivery-scaled graphs for imagination. `observe` takes the replayed graph so the posterior sees the same drops as the heads.
  - `dreamer.py`: imagination starts from `rssm.imagined(graph)`, and rebuilt imagination graphs use imagination links.
  - `train.py`: realistic runs get the suffix `_realistic`, for example `codreamer_rebuilt_realistic_<task>_n<robots>_s<seed>`.
- Gathered links and learned chooser, off unless set in `model.comm`:
  - `configs/model/_base_.yaml`: `comm.delivery` (`logistic` or `gaussian`), `comm.should_sample_imagined`, `comm.chooser` (`nearest` or `learned`), `comm.chooser_units` and the Gumbel temperature schedule.
  - `rssm.py`: `choose` applies the learned receive cap from each robot's recurrent state in `obs_step` and `img_step_rebuilt`. `anneal` lowers the temperature after each update.
  - `dreamer.py`: acting, the replayed graph and imagination use the chosen links. Rebuilt imagination stacks the graphs the rollout used.
  - `configs/env/vmas_flocking.yaml`: VMAS Flocking with Discovery's training settings.
  - `configs/env/vmas_moving_flocking.yaml`: Flocking without a target in a walled 1 m arena (`co_imaginer/moving_flocking.py`). Obstacles cross it at a random speed in `obstacle_speed_range`, turn with `turn_probability` per step, and `n_patrols` more slide along the walls. Hitting an obstacle costs the robot-robot collision reward.
  - `train.py`: run names add `_sampled`, `_learned` and `_k<k>` for those settings.

- Resume, off unless `resume=True`:
  - `trainer.py`: `checkpoint_state` saves the step, weights, optimizers, learning-rate schedule and replay buffer in every checkpoint.
  - `buffer.py`: `state_dict` drops the stored latents, which restart at zero, as in DreamerV3. `load_state_dict` restores the rest.
  - `train.py`: with `resume=True`, training continues from the newer of `latest.pt` and `checkpoint.pt` in `logdir`, up to `env.steps`, and logs to W&B as `<run>_from<step>`.

## How to revert CoDreamer
- Turn it off without touching code: `model.comm.enabled=False`, the default. A test (`tests/test_rssm.py`) checks that the model is then identical to IDreamer, weight for weight.
- Remove it from the code: `git revert` the CoDreamer commits, or restore the files listed above from the `idreamer-vmas-fixes` branch with `git checkout idreamer-vmas-fixes -- <file>`. Then delete `co_imaginer/graph.py`, `tests/test_graph.py`, `tests/test_buffer.py` and `tests/test_rssm.py`, and set `pythonpath = ["."]` back in `pyproject.toml`.
- Undo only realistic links: run with `model.comm.links=perfect` (the default, identical to before), or `git revert` the realistic links commit.
- Undo only the dense GATv2 speed fix: run with `model.comm.dense=False` (sparse torch_geometric path, same weights and checkpoints), or `git revert` the dense GATv2 commit.
- Every CoDreamer change in the code carries a comment that names CoDreamer, the graph or the comm switch, so `git grep -n -i "codreamer\|graph\|comm" third_party/r2dreamer` lists them.

## Run
`MUJOCO_GL=egl PYTHONPATH=. uv run python third_party/r2dreamer/train.py logdir=runs/<name> env.steps=1e5 env.eval_episode_num=0`

CoDreamer on Discovery: `PYTHONPATH=. uv run python third_party/r2dreamer/train.py env=vmas_discovery model.comm.enabled=True logdir=runs/<name>`

With rendering off, the default 5e5-transition buffer fits the RTX 4060. A 20K-step run peaked at 6.9 GB of 8 GB, desktop included.
