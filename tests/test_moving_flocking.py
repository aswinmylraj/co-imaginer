import pytest
import torch

from co_imaginer.vmas_agents import VmasAgents


@pytest.mark.parametrize(
    ("start", "velocity", "expected_pos", "expected_vel"),
    [
        ([0.0, 0.0], [0.2, 0.0], [0.02, 0.0], [0.2, 0.0]),
        ([0.99, 0.0], [0.2, 0.0], [1.0, 0.0], [-0.2, 0.0]),
        ([0.0, -0.99], [0.0, -0.2], [0.0, -1.0], [0.0, 0.2]),
    ],
)
def test_pre_step(start, velocity, expected_pos, expected_vel):
    env = VmasAgents("moving_flocking", 2, 4, 100, 0, "cpu")
    scenario = env._env.scenario
    obstacle = scenario.obstacles[0]
    obstacle.set_pos(torch.tensor([start, start]), None)
    scenario.obstacle_vel[:, 0] = torch.tensor(velocity)
    scenario.pre_step()
    torch.testing.assert_close(obstacle.state.pos, torch.tensor([expected_pos] * 2))
    torch.testing.assert_close(
        scenario.obstacle_vel[:, 0], torch.tensor([expected_vel] * 2)
    )


def test_make_world():
    env = VmasAgents("moving_flocking", 2, 4, 100, 0, "cpu")
    done = torch.ones(env.env_num, dtype=torch.bool)
    for _ in range(60):
        _, done = env.step(torch.ones(env.env_num, 2), done)
    positions = torch.stack([agent.state.pos for agent in env._env.agents])
    assert positions.abs().max() <= 1.0 + 1e-6
    assert len(env._env.world.agents) == 4
    assert env.observation_space["obs"].shape == (16,)
