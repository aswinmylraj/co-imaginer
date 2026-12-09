import math

import torch
from vmas.scenarios.flocking import HeuristicPolicy as FlockingHeuristic
from vmas.scenarios.flocking import Scenario as Flocking


class HeuristicPolicy(FlockingHeuristic):
    def compute_action(self, observation: torch.Tensor, u_range: float) -> torch.Tensor:
        no_target = torch.zeros_like(observation[:, :2])
        flocking_layout = torch.cat(
            [observation[:, :4], no_target, observation[:, 4:]], 1
        )
        return super().compute_action(flocking_layout, u_range)


def random_heading(shape: torch.Size, device: torch.device) -> torch.Tensor:
    angle = torch.rand(shape, device=device) * 2 * math.pi
    return torch.stack([angle.cos(), angle.sin()], -1)


class Scenario(Flocking):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.speed_range = kwargs.pop("obstacle_speed_range", (0.1, 0.3))
        self.turn_probability = kwargs.pop("turn_probability", 0.02)
        self.n_patrols = kwargs.pop("n_patrols", 4)
        kwargs["n_obstacles"] = kwargs.get("n_obstacles", 5) + self.n_patrols
        world = super().make_world(batch_dim, device, **kwargs)
        # Flocking builds World without bounds, so robots could leave the obstacles' arena.
        world._x_semidim = self.x_dim
        world._y_semidim = self.y_dim
        world._agents.remove(self._target)
        self.obstacle_vel = torch.zeros(
            batch_dim, len(self.obstacles), world.dim_p, device=device
        )
        return world

    def reset_world_at(self, env_index: int | None = None):
        super().reset_world_at(env_index)
        batch = self.world.batch_dim if env_index is None else 1
        low, high = self.speed_range
        speed = torch.rand(batch, len(self.obstacles), 1, device=self.world.device)
        speed = low + (high - low) * speed
        vel = speed * random_heading(speed.shape[:2], self.world.device)
        pos, vel[:, -self.n_patrols :] = self.patrol_start(speed[:, -self.n_patrols :])
        if env_index is None:
            self.obstacle_vel = vel
        else:
            self.obstacle_vel[env_index] = vel[0]
        for i, obstacle in enumerate(self.obstacles[-self.n_patrols :]):
            obstacle.set_pos(pos[:, i] if env_index is None else pos[0, i], env_index)

    def patrol_start(self, speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.world.device
        batch = speed.shape[0]
        bound = torch.tensor([self.x_dim, self.y_dim], device=device)
        side = torch.arange(self.n_patrols, device=device) % 4
        is_wall_axis = torch.nn.functional.one_hot(side % 2, 2).bool()
        wall = torch.where(side < 2, 1.0, -1.0)[:, None] * bound
        along = (torch.rand(batch, self.n_patrols, 1, device=device) * 2 - 1) * bound
        heading = torch.randint(0, 2, (batch, self.n_patrols, 1), device=device) * 2 - 1
        pos = torch.where(is_wall_axis, wall, along)
        vel = torch.where(is_wall_axis, 0.0, heading * speed)
        return pos, vel

    def reward(self, agent):
        reward = super().reward(agent)
        hits = sum(
            self.world.get_distance(agent, obstacle) <= self.min_collision_distance
            for obstacle in self.obstacles
        )
        obstacle_rew = hits * self.collision_reward
        agent.collision_rew = agent.collision_rew + obstacle_rew
        return reward + obstacle_rew

    def observation(self, agent):
        return torch.cat(
            [agent.state.pos, agent.state.vel, agent.sensors[0].measure()], -1
        )

    def turn(self):
        n_free = len(self.obstacles) - self.n_patrols
        free = self.obstacle_vel[:, :n_free]
        is_turning = (
            torch.rand(free.shape[:2], device=self.world.device) < self.turn_probability
        )
        speed = free.norm(dim=-1, keepdim=True)
        turned = speed * random_heading(free.shape[:2], self.world.device)
        self.obstacle_vel[:, :n_free] = torch.where(is_turning[..., None], turned, free)

    def pre_step(self):
        self.turn()
        bound = torch.tensor([self.x_dim, self.y_dim], device=self.world.device)
        for i, obstacle in enumerate(self.obstacles):
            pos = obstacle.state.pos + self.obstacle_vel[:, i] * self.world.dt
            is_outside = pos.abs() > bound
            self.obstacle_vel[:, i] = torch.where(
                is_outside, -self.obstacle_vel[:, i], self.obstacle_vel[:, i]
            )
            obstacle.set_pos(torch.maximum(torch.minimum(pos, bound), -bound), None)
