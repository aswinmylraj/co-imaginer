import argparse
import sys
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import find_checkpoint, load_agent

from co_imaginer.evaluation import AgentPolicy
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


@torch.no_grad()
def record(agent, config, seed: int, steps: int, device: str) -> list[np.ndarray]:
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
    policy = AgentPolicy(agent)
    action = policy.reset(envs.env_num)
    done = torch.ones(envs.env_num, dtype=torch.bool)
    frames = []
    for _ in range(steps):
        transition, done = envs.step(action, done)
        frames.append(envs.render())
        action = policy(transition)
    return frames


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    checkpoint = find_checkpoint(args.run_dir, args.checkpoint)
    agent, config = load_agent(args.run_dir, checkpoint, args.device)
    frames = record(agent, config, args.seed, args.steps, args.device)
    output = args.output or args.run_dir / f"video_seed{args.seed}.mp4"
    write_video(frames, output, args.fps)
    print(output)
    return output


if __name__ == "__main__":
    main()
