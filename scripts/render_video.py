import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import find_checkpoint, load_agent

from co_imaginer.evaluation import AgentPolicy, Policy
from co_imaginer.vmas_agents import VmasAgents


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    height, width = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width - width % 2
        stream.height = height - height % 2
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            image = np.ascontiguousarray(frame[: stream.height, : stream.width])
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class SeparateRng:
    def __init__(self, seed: int, device: str) -> None:
        self.device = torch.device(device)
        outside = self._get()
        torch.manual_seed(seed)
        self.state = self._get()
        self._set(outside)

    def _get(self) -> tuple:
        if self.device.type == "cuda":
            return torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        return (torch.get_rng_state(),)

    def _set(self, state: tuple) -> None:
        torch.set_rng_state(state[0])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state[1], self.device)

    def __call__(self, fn: Callable, *args):
        outside = self._get()
        self._set(self.state)
        try:
            return fn(*args)
        finally:
            self.state = self._get()
            self._set(outside)


@torch.no_grad()
def record(
    make_policy: Callable[[VmasAgents], Policy],
    config,
    seed: int,
    steps: int,
    device: str,
) -> list[np.ndarray]:
    n_agents = int(config.env.n_agents)
    envs = VmasAgents(
        config.env.task.split("_", 1)[1],
        1,
        n_agents,
        config.env.max_steps,
        seed,
        device,
        **config.env.scenario_kwargs,
    )
    policy = make_policy(envs)
    policy_rng = SeparateRng(seed, device)
    action = policy_rng(policy.reset, envs.env_num)
    done = torch.ones(envs.env_num, dtype=torch.bool)
    frames = []
    for _ in range(steps):
        transition, done = envs.step(action, done)
        frames.append(envs.render())
        action = policy_rng(policy, transition)
    return frames


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    checkpoint = find_checkpoint(args.run_dir, args.checkpoint)
    agent, config = load_agent(args.run_dir, checkpoint, args.device)
    frames = record(
        lambda envs: AgentPolicy(agent), config, args.seed, args.steps, args.device
    )
    output = args.output or args.run_dir / f"video_seed{args.seed}.mp4"
    write_video(frames, output, args.fps)
    print(output)
    return output


if __name__ == "__main__":
    main()
