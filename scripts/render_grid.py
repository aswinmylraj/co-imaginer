import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import find_checkpoint, load_agent
from render_video import record, write_video

from co_imaginer.evaluation import AgentPolicy, RandomPolicy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="label=run_dir")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def tile(panels: list[np.ndarray], columns: int) -> np.ndarray:
    height, width = panels[0].shape[:2]
    rows = -(-len(panels) // columns)
    grid = np.full((rows * height, columns * width, 3), 255, dtype=np.uint8)
    for i, panel in enumerate(panels):
        row, column = divmod(i, columns)
        grid[
            row * height : (row + 1) * height, column * width : (column + 1) * width
        ] = panel
    return grid


def labelled(frame: np.ndarray, text: str, width: int) -> np.ndarray:
    height = round(frame.shape[0] * width / frame.shape[1])
    image = Image.fromarray(frame).resize((width, height))
    ImageDraw.Draw(image).text((8, 8), text, fill=(0, 0, 0))
    return np.asarray(image)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    panels = []
    for entry in args.runs:
        label, run_dir = entry.split("=", 1)
        run_dir = Path(run_dir)
        agent, config = load_agent(run_dir, find_checkpoint(run_dir, None), args.device)
        panels.append((label, lambda envs, agent=agent: AgentPolicy(agent), config))
    if args.random:
        panels.insert(
            0,
            (
                "random",
                lambda envs: RandomPolicy(envs.action_space.shape[0]),
                panels[0][2],
            ),
        )
    frames = []
    for start, seed in enumerate(args.seeds, 1):
        clips = [
            record(make_policy, config, seed, args.steps, args.device)
            for _, make_policy, config in panels
        ]
        for step in range(args.steps):
            frames.append(
                tile(
                    [
                        labelled(clip[step], f"{label}  start {start}", args.width)
                        for (label, _, _), clip in zip(panels, clips)
                    ],
                    args.columns,
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_video(frames, args.output, args.fps)
    print(args.output)
    return args.output


if __name__ == "__main__":
    main()
