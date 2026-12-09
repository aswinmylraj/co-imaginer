import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from paper_figures import read_curve, seed_stats, speed_table


@pytest.mark.parametrize(
    ("values", "expected_mean", "expected_std"),
    [([1.0, 2.0, 3.0], 2.0, 1.0), ([-0.5, -0.5, -0.5], -0.5, 0.0)],
)
def test_seed_stats(values, expected_mean, expected_std):
    mean, std = seed_stats(values)
    assert mean == pytest.approx(expected_mean)
    assert std == pytest.approx(expected_std)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([{"step": 1, "episode/score": 2.0}, {"step": 2, "train/x": 0.1}], [(1, 2.0)]),
        ([{"step": 5, "train/x": 0.1}], []),
    ],
)
def test_read_curve(tmp_path, rows, expected):
    path = tmp_path / "metrics.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert read_curve(path) == expected


@pytest.mark.parametrize("has_ppo", [True, False])
def test_speed_table(tmp_path, has_ppo):
    for folder in ("pass1", "pass2"):
        (tmp_path / folder).mkdir()
    (tmp_path / "pass1" / "disc8_x_s0.json").write_text(
        json.dumps({"world_model": {"imagined_steps_per_second": 100.0}})
    )
    (tmp_path / "pass2" / "disc8_x_s0.json").write_text(
        json.dumps({"inference_ms": {"median": 7.0, "p95": 9.0}})
    )
    if has_ppo:
        run = tmp_path / "pass2" / "ppo" / "ippo_discovery_n8_s0"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(
            json.dumps({"trained_policy": {"inference_ms": {"median": 1.5}}})
        )
    table = speed_table(tmp_path)
    assert table["disc8_x_s0"] == {
        "imagined_steps_per_second": 100.0,
        "inference_ms": 7.0,
    }
    assert ("ippo_discovery_n8_s0" in table) == has_ppo
    if has_ppo:
        assert math.isnan(table["ippo_discovery_n8_s0"]["imagined_steps_per_second"])
        assert table["ippo_discovery_n8_s0"]["inference_ms"] == 1.5
