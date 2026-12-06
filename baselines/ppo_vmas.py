import argparse
import copy
import json
import time
from pathlib import Path

import torch
from benchmarl.algorithms import IppoConfig, MappoConfig
from benchmarl.environments.vmas.common import VmasClass
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from tensordict import TensorDict
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from co_imaginer.evaluation import RandomPolicy, episode_metrics, rollout
from co_imaginer.vmas_agents import VmasAgents, scenario_module

ALGORITHMS = {"ippo": IppoConfig, "mappo": MappoConfig}

TASK_KWARGS = {
    "discovery": {
        "max_steps": 100,
        "n_agents": 8,
        "n_targets": 7,
        "lidar_range": 0.35,
        "covering_range": 0.25,
        "agents_per_target": 2,
        "targets_respawn": True,
        "shared_reward": True,
    },
    "moving_flocking": {
        "max_steps": 100,
        "n_agents": 16,
        "obstacle_speed_range": (0.1, 0.3),
        "turn_probability": 0.02,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASK_KWARGS), default="discovery")
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default="ippo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-agents", type=int)
    parser.add_argument("--frames", type=int, default=3_000_000)
    parser.add_argument("--frames-per-batch", type=int, default=6000)
    parser.add_argument("--n-envs", type=int, default=60)
    parser.add_argument("--eval-interval", type=int, default=120_000)
    parser.add_argument("--checkpoint-interval", type=int, default=600_000)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--should-continue-training", action="store_true")
    parser.add_argument(
        "--should-use-tanh-normal", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--test-worlds", type=int, default=64)
    parser.add_argument("--test-steps", type=int, default=405)
    parser.add_argument("--test-seed", type=int, default=1000)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("logdir/ppo_vmas"))
    return parser.parse_args()


def task_kwargs(task: str, n_agents: int | None = None) -> dict:
    kwargs = copy.deepcopy(TASK_KWARGS[task])
    if n_agents is not None:
        kwargs["n_agents"] = n_agents
    return kwargs


class ScenarioTask(VmasClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        scenario = scenario_module(self.name.lower()).Scenario()
        return lambda: VmasEnv(
            scenario=scenario,
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            categorical_actions=True,
            clamp_actions=True,
            **config,
        )


class BenchmarlPolicy:
    def __init__(self, experiment: Experiment, u_range: torch.Tensor) -> None:
        self.policy = experiment.policy
        self.group = next(iter(experiment.group_map))
        self.u_range = u_range
        self.device = next(self.policy.parameters()).device

    def reset(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.u_range.shape[-1])

    def __call__(self, transition: TensorDict) -> torch.Tensor:
        n_agents = self.u_range.shape[0]
        observation = transition["obs"].view(-1, n_agents, transition["obs"].shape[-1])
        inputs = TensorDict(
            {
                self.group: TensorDict(
                    {"observation": observation.to(self.device)},
                    batch_size=observation.shape[:2],
                )
            },
            batch_size=observation.shape[:1],
        )
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            action = self.policy(inputs).get((self.group, "action"))
        action = action.to(self.u_range.device) / self.u_range
        return action.reshape(-1, action.shape[-1])


def make_envs(task: str, kwargs: dict, worlds: int, seed: int, device: str):
    scenario_kwargs = {
        k: v for k, v in kwargs.items() if k not in ("n_agents", "max_steps")
    }
    return VmasAgents(
        task,
        worlds,
        kwargs["n_agents"],
        kwargs["max_steps"],
        seed,
        device,
        **scenario_kwargs,
    )


def policy_metrics(
    task: str,
    kwargs: dict,
    make_policy,
    worlds: int,
    steps: int,
    seed: int,
    device: str,
) -> dict:
    envs = make_envs(task, kwargs, worlds, seed, device)
    trajectory = rollout(envs, make_policy(envs), steps, kwargs["n_agents"])
    episodes = episode_metrics(trajectory)
    return {
        "episodes": episodes.episodes,
        "return_mean": episodes.mean_return,
        "return_std": episodes.std_return,
        "collisions_mean": episodes.mean_collisions,
        "inference_ms": trajectory.inference_ms,
    }


def build_experiment(
    args: argparse.Namespace, kwargs: dict, save_folder: Path
) -> Experiment:
    experiment_config = ExperimentConfig.get_from_yaml()
    experiment_config.sampling_device = args.device
    experiment_config.train_device = args.device
    experiment_config.buffer_device = args.device
    experiment_config.max_n_frames = args.frames
    experiment_config.on_policy_collected_frames_per_batch = args.frames_per_batch
    experiment_config.on_policy_n_envs_per_worker = args.n_envs
    experiment_config.evaluation_interval = args.eval_interval
    experiment_config.evaluation_episodes = 32
    experiment_config.render = False
    experiment_config.loggers = ["csv"]
    experiment_config.save_folder = str(save_folder)
    experiment_config.checkpoint_interval = args.checkpoint_interval
    experiment_config.checkpoint_at_end = True
    if args.restore is not None:
        experiment_config.restore_file = str(args.restore)

    algorithm_config = ALGORITHMS[args.algorithm].get_from_yaml()
    algorithm_config.use_tanh_normal = args.should_use_tanh_normal
    return Experiment(
        task=ScenarioTask(args.task.upper(), kwargs),
        algorithm_config=algorithm_config,
        model_config=MlpConfig.get_from_yaml(),
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=args.seed,
        config=experiment_config,
    )


def main() -> None:
    args = parse_args()
    kwargs = task_kwargs(args.task, args.n_agents)
    run = f"{args.algorithm}_{args.task}_n{kwargs['n_agents']}_s{args.seed}"
    save_folder = args.out / run
    save_folder.mkdir(parents=True, exist_ok=True)

    test_setup = {
        "task": args.task,
        "kwargs": kwargs,
        "worlds": args.test_worlds,
        "steps": args.test_steps,
        "seed": args.test_seed,
        "device": args.device,
    }
    random_stats = policy_metrics(
        make_policy=lambda envs: RandomPolicy(
            envs.action_space.shape[0], args.test_seed
        ),
        **test_setup,
    )
    print(f"random policy: {random_stats}", flush=True)

    experiment = build_experiment(args, kwargs, save_folder)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    if args.restore is None or args.should_continue_training:
        experiment.run()
    wall_clock = time.time() - start

    trained_stats = policy_metrics(
        make_policy=lambda envs: BenchmarlPolicy(experiment, envs._u_range),
        **test_setup,
    )
    summary = {
        "algorithm": args.algorithm,
        "task": args.task,
        "task_kwargs": kwargs,
        "seed": args.seed,
        "frames": args.frames,
        "use_tanh_normal": args.should_use_tanh_normal,
        "restored_from": str(args.restore) if args.restore else None,
        "test": {k: test_setup[k] for k in ("worlds", "steps", "seed")},
        "wall_clock_s": wall_clock,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else 0.0,
        "random_policy": random_stats,
        "trained_policy": trained_stats,
        "folder": str(experiment.folder_name),
    }
    (save_folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
