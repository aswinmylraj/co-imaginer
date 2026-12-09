import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from make_figures import binned_curve, setup_axes

SEEDS = (0, 1, 2)
HORIZONS = ("15", "30", "50")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
COLUMN_WIDTH = 3.5
TASKS = {
    "discovery": {"title": "Discovery, 8 robots", "prefix": "disc8"},
    "flocking": {"title": "Flocking, 16 robots", "prefix": "flock16"},
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--output", type=Path, default=Path("documentation/figures/results")
    )
    return parser.parse_args(argv)


def seed_stats(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1))


def read_curve(path: Path) -> list[tuple[int, float]]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line)
    return [
        (row["step"], row["episode/score"]) for row in rows if "episode/score" in row
    ]


def speed_table(root: Path) -> dict[str, dict[str, float]]:
    table = {}
    for path in sorted((root / "pass2").glob("*.json")):
        imagined = json.loads((root / "pass1" / path.name).read_text())
        table[path.stem] = {
            "imagined_steps_per_second": imagined["world_model"][
                "imagined_steps_per_second"
            ],
            "inference_ms": json.loads(path.read_text())["inference_ms"]["median"],
        }
    for path in sorted((root / "pass2" / "ppo").glob("*/summary.json")):
        trained = json.loads(path.read_text())["trained_policy"]
        table[path.parent.name] = {
            "imagined_steps_per_second": float("nan"),
            "inference_ms": trained["inference_ms"]["median"],
        }
    return table


def eval_paths(runs: Path, task: str, method: str) -> list[Path]:
    if task == "discovery":
        if method == "codreamer":
            name = "codreamer_frozen_perfect_n8_s{}_realistic_nocap.json"
        else:
            name = "disc8_" + method + "_s{}.json"
        return [runs / "eval_disc8" / name.format(seed) for seed in SEEDS]
    folder = "eval_out_flock_base" if method == "codreamer" else "eval_out"
    return [runs / folder / "eval" / f"flock16_{method}_s{seed}.json" for seed in SEEDS]


def eval_results(runs: Path, task: str, method: str) -> list[dict]:
    return [json.loads(path.read_text()) for path in eval_paths(runs, task, method)]


def returns(runs: Path, task: str, method: str) -> tuple[float, float]:
    return seed_stats([r["return_mean"] for r in eval_results(runs, task, method)])


def curve_paths(runs: Path, task: str, method: str) -> list[Path]:
    prefix = TASKS[task]["prefix"]
    paths = []
    for seed in SEEDS:
        run = f"{prefix}_{method}_s{seed}"
        pod = (
            f"{run}_pod"
            if method in ("idreamer", "codreamer")
            else f"{prefix}_{method}_pod"
        )
        paths.append(runs / pod / "runs" / run / "metrics.jsonl")
    return paths


def figure(height: float, columns: int = 2):
    fig, axes = plt.subplots(
        1, columns, figsize=(COLUMN_WIDTH, height), constrained_layout=True
    )
    for axis in np.atleast_1d(axes):
        setup_axes(axis)
    return fig, axes


def plot_graph_f1(runs: Path, output: Path) -> Path:
    fig, axes = figure(1.75)
    lines = (
        ("codreamer", ORANGE, "o", "CoDreamer"),
        ("rebuilt_learned", BLUE, "s", "Ours, learned"),
    )
    hours = [int(h) for h in HORIZONS]
    for axis, task in zip(axes, TASKS):
        for method, color, marker, label in lines:
            results = eval_results(runs, task, method)
            for source, style, suffix in (
                ("world_model", "-", "predicted"),
                ("frozen", "--", "start graph"),
            ):
                stats = [
                    seed_stats([r[source]["graph_f1"][h] for r in results])
                    for h in HORIZONS
                ]
                axis.errorbar(
                    hours,
                    [m for m, _ in stats],
                    yerr=[s for _, s in stats],
                    color=color,
                    marker=marker,
                    markersize=4,
                    linestyle=style,
                    linewidth=1.2,
                    capsize=2,
                    label=f"{label}, {suffix}",
                )
        axis.set_title(TASKS[task]["title"], fontsize=8)
        axis.set_xticks(hours)
        axis.set_xlabel("Imagined steps", fontsize=8)
        axis.tick_params(labelsize=7)
    axes[0].set_ylabel("Graph F1", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=6.5,
        frameon=False,
    )
    path = output / "graph_f1_horizon.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_receive_cap(runs: Path, output: Path) -> Path:
    fig, axes = figure(1.6)
    caps = (("rebuilt_k1", "1"), ("rebuilt_k2", "2"), ("rebuilt_k4", "4"))
    caps += (("rebuilt_kall", "all"),)
    for axis, task in zip(axes, TASKS):
        nearest = [returns(runs, task, method) for method, _ in caps]
        x = np.arange(len(caps))
        axis.errorbar(
            x,
            [m for m, _ in nearest],
            yerr=[s for _, s in nearest],
            color=AQUA,
            marker="^",
            markersize=4,
            linewidth=1.2,
            capsize=2,
            label="Ours, nearest",
        )
        learned, spread = returns(runs, task, "rebuilt_learned")
        axis.errorbar(
            [1.15],
            [learned],
            yerr=[spread],
            color=BLUE,
            marker="s",
            markersize=5,
            linestyle="none",
            capsize=2,
            label="Ours, learned",
        )
        baseline, _ = returns(runs, task, "codreamer")
        axis.axhline(baseline, color=ORANGE, linestyle="--", linewidth=1.2)
        axis.plot([], [], color=ORANGE, linestyle="--", label="CoDreamer")
        axis.set_xticks(x, [label for _, label in caps])
        axis.set_xlabel("Receive cap $k$", fontsize=8)
        axis.set_title(TASKS[task]["title"], fontsize=8)
        axis.tick_params(labelsize=7)
    axes[0].set_ylabel("Return", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        fontsize=6.5,
        frameon=False,
    )
    path = output / "receive_cap.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_learning_curves(runs: Path, wandb_cache: Path, output: Path) -> Path:
    fig, axes = figure(1.75)
    remote = json.loads(wandb_cache.read_text())
    methods = (
        ("idreamer", GREY, ":", "IDreamer"),
        ("codreamer", ORANGE, "--", "CoDreamer"),
        ("rebuilt_kall", AQUA, "-.", "Ours, all senders"),
        ("rebuilt_learned", BLUE, "-", "Ours, learned"),
    )
    edges = np.linspace(0, 100_000, 26)
    centres = (edges[:-1] + edges[1:]) / 2 / 1000
    for axis, task in zip(axes, TASKS):
        for method, color, style, label in methods:
            if task == "discovery" and method in ("idreamer", "codreamer"):
                curves = [
                    remote[f"{method}_vmas_discovery_n8_s{seed}"] for seed in SEEDS
                ]
            else:
                curves = [read_curve(path) for path in curve_paths(runs, task, method)]
            binned = np.stack([binned_curve(curve, edges) for curve in curves])
            mean = np.nanmean(binned, axis=0)
            spread = np.nanstd(binned, axis=0, ddof=1)
            axis.plot(centres, mean, color=color, linestyle=style, linewidth=1.2)
            axis.fill_between(
                centres, mean - spread, mean + spread, color=color, alpha=0.12, lw=0
            )
            axis.plot([], [], color=color, linestyle=style, label=label)
        axis.set_title(TASKS[task]["title"], fontsize=8)
        axis.set_xlabel("Robot steps (thousands)", fontsize=8)
        axis.tick_params(labelsize=7)
    axes[0].set_ylabel("Training return", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=6.5,
        frameon=False,
    )
    path = output / "learning_curves.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_speed(speed_root: Path, output: Path) -> Path:
    table = speed_table(speed_root)
    methods = (
        ("idreamer", "IDreamer"),
        ("codreamer", "CoDreamer"),
        ("rebuilt_kall", "Ours, all senders"),
        ("rebuilt_k2", "Ours, nearest 2"),
        ("rebuilt_learned", "Ours, learned 2"),
        ("ippo", "IPPO"),
        ("mappo", "MAPPO"),
    )
    ppo_tasks = {"discovery": "discovery_n8", "flocking": "moving_flocking_n16"}

    def row(task: str, method: str) -> dict[str, float]:
        if method in ("ippo", "mappo"):
            return table[f"{method}_{ppo_tasks[task]}_s0"]
        return table[f"{TASKS[task]['prefix']}_{method}_s0"]

    fig, axes = figure(1.9)
    y = np.arange(len(methods))[::-1]
    height = 0.38
    for axis, key, scale, label in (
        (axes[0], "imagined_steps_per_second", 1000, "Imagined steps per second (K)"),
        (axes[1], "inference_ms", 1, "Inference time (ms)"),
    ):
        for offset, task, color, hatch in (
            (height / 2, "discovery", BLUE, None),
            (-height / 2, "flocking", ORANGE, "////"),
        ):
            values = [row(task, method)[key] / scale for method, _ in methods]
            axis.barh(
                y + offset,
                np.nan_to_num(values),
                height=height * 0.9,
                color=color,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.5,
                label=TASKS[task]["title"],
            )
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", color="#e4e4e1", linewidth=0.6)
        axis.set_xlabel(label, fontsize=7)
        axis.tick_params(labelsize=6.5)
        axis.set_yticks(y, [name for _, name in methods] if axis is axes[0] else [])
    for position, (method, _) in zip(y, methods):
        if method in ("ippo", "mappo"):
            axes[0].text(8, position, "no world model", va="center", fontsize=6)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=6.5,
        frameon=False,
    )
    path = output / "speed.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.family": "serif", "hatch.linewidth": 0.5})
    args.output.mkdir(parents=True, exist_ok=True)
    written = [
        plot_graph_f1(args.runs, args.output),
        plot_receive_cap(args.runs, args.output),
        plot_learning_curves(
            args.runs, args.runs / "paper_figures" / "wandb_disc8.json", args.output
        ),
        plot_speed(args.runs / "speed_out" / "speed_eval" / "speed", args.output),
    ]
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
