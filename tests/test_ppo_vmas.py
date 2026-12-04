import math

import pytest

from baselines.ppo_vmas import TASK_KWARGS, policy_metrics, task_kwargs
from co_imaginer.evaluation import RandomPolicy


@pytest.mark.parametrize(
    ("task", "n_agents", "expected_agents"),
    [("discovery", None, 8), ("discovery", 4, 4), ("moving_flocking", None, 16)],
)
def test_task_kwargs(task: str, n_agents: int | None, expected_agents: int) -> None:
    kwargs = task_kwargs(task, n_agents)
    assert kwargs["n_agents"] == expected_agents
    assert {k: v for k, v in kwargs.items() if k != "n_agents"} == {
        k: v for k, v in TASK_KWARGS[task].items() if k != "n_agents"
    }
    kwargs["max_steps"] = -1
    assert TASK_KWARGS[task]["max_steps"] == 100


@pytest.mark.parametrize("task", ["discovery", "moving_flocking"])
def test_policy_metrics(task: str) -> None:
    kwargs = {**task_kwargs(task, 4), "max_steps": 10}
    stats = policy_metrics(
        task=task,
        kwargs=kwargs,
        make_policy=lambda envs: RandomPolicy(envs.action_space.shape[0], 0),
        worlds=2,
        steps=23,
        seed=0,
        device="cpu",
    )
    assert stats["episodes"] == 4
    assert math.isfinite(stats["return_mean"])
    assert stats["collisions_mean"] >= 0.0
