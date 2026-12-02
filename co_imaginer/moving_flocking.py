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


class Scenario(Flocking):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.obstacle_speed = kwargs.pop("obstacle_speed", 0.2)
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
        angle = torch.rand(batch, len(self.obstacles), device=self.world.device)
        angle = angle * 2 * math.pi
        vel = self.obstacle_speed * torch.stack([angle.cos(), angle.sin()], -1)
        if env_index is None:
            self.obstacle_vel = vel
        else:
            self.obstacle_vel[env_index] = vel[0]

    def observation(self, agent):
        return torch.cat(
            [agent.state.pos, agent.state.vel, agent.sensors[0].measure()], -1
        )

    def pre_step(self):
        bound = torch.tensor([self.x_dim, self.y_dim], device=self.world.device)
        for i, obstacle in enumerate(self.obstacles):
            pos = obstacle.state.pos + self.obstacle_vel[:, i] * self.world.dt
            is_outside = pos.abs() > bound
            self.obstacle_vel[:, i] = torch.where(
                is_outside, -self.obstacle_vel[:, i], self.obstacle_vel[:, i]
            )
            obstacle.set_pos(torch.maximum(torch.minimum(pos, bound), -bound), None)
