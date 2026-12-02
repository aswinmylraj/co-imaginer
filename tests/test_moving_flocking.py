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
    scenario.turn_probability = 0.0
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


def test_patrol_start():
    env = VmasAgents("moving_flocking", 2, 4, 100, 0, "cpu")
    scenario = env._env.scenario
    speed = torch.full((3, 4, 1), 0.2)
    pos, vel = scenario.patrol_start(speed)
    assert pos.shape == vel.shape == (3, 4, 2)
    on_wall = pos.abs() == 1.0
    assert on_wall.sum(-1).eq(1).all()
    assert torch.equal(on_wall[0, :, 0], torch.tensor([True, False, True, False]))
    assert vel[on_wall].eq(0).all()
    assert vel[~on_wall].abs().eq(0.2).all()
    assert torch.equal(pos[0, :, 0].sign()[::2], torch.tensor([1.0, -1.0]))
    for _ in range(30):
        scenario.pre_step()
    patrols = torch.stack([o.state.pos for o in scenario.obstacles[-4:]], 1)
    assert patrols.abs().eq(1.0).any(-1).all()


@pytest.mark.parametrize(("n_hit", "expected"), [(0, 0.0), (1, -0.1), (2, -0.2)])
def test_reward(n_hit, expected):
    env = VmasAgents("moving_flocking", 1, 4, 100, 0, "cpu")
    scenario = env._env.scenario
    corners = [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]
    for agent, corner in zip(scenario.world.agents, corners):
        agent.set_pos(torch.tensor([corner]), None)
    for i, obstacle in enumerate(scenario.obstacles):
        obstacle.set_pos(torch.tensor([corners[0] if i < n_hit else [0.0, 0.0]]), None)
    robot = scenario.world.agents[0]
    scenario.reward(robot)
    torch.testing.assert_close(scenario.reward(robot), torch.tensor([expected]))


@pytest.mark.parametrize("turn_probability", [0.0, 1.0])
def test_turn(turn_probability):
    env = VmasAgents("moving_flocking", 2, 4, 100, 0, "cpu")
    scenario = env._env.scenario
    scenario.turn_probability = turn_probability
    before = scenario.obstacle_vel.clone()
    scenario.turn()
    after = scenario.obstacle_vel
    torch.testing.assert_close(after.norm(dim=-1), before.norm(dim=-1))
    assert torch.equal(after[:, -4:], before[:, -4:])
    assert torch.equal(after[:, :-4], before[:, :-4]) == (turn_probability == 0.0)
