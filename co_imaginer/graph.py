# CoDreamer communication graph and message layer, PLAN.md item 7.
#
# CoDreamer (Toledo and Prorok, arXiv:2406.13600) lets robots exchange messages
# with a graph neural network. This file holds the two pieces every CoDreamer
# module uses:
#   AgentGraph  who can talk to whom: robots of the same world within range C.
#   GraphLayer  one GATv2 attention layer that sends messages along those edges
#               and appends the received message to each robot's own features.
# The RSSM (third_party/r2dreamer/rssm.py) and the reward, continue, actor and
# critic heads (networks.py, dreamer.py) call these. With model.comm.enabled
# False, nothing here is used and the model is exactly IDreamer.
#
# Speed fix (dense GATv2): each world has only a handful of robots, so the
# layer computes attention on a small (robots x robots) grid per world with an
# in-range mask, instead of PyG's sparse edge lists. The maths and the weights
# are the same as torch_geometric's GATv2Conv, which tests/test_graph.py checks.
# dense=False (model.comm.dense) gathers at most k senders per receiver instead,
# so only those pairs are computed, with shapes fixed for torch.compile.
#
# Realistic links (PLAN.md item 9, proposal Sec. Proposed Approach). A Links
# object turns the perfect graph into a lossy one in two ways:
#   delivery  each in-range message arrives with a probability that falls with
#             distance (log-distance path loss, Eq. 1 in the proposal).
#             On real data (acting and replayed steps) each link is sampled as
#             delivered or dropped. In imagination nothing is sampled: the
#             delivery probability scales the GATv2 attention weights instead.
#   receive cap  each robot listens to at most k neighbours, the k nearest
#             whose messages arrive.
# links=None is the perfect graph, exactly as before.
#
# To undo: see "How to revert CoDreamer" in third_party/r2dreamer/UPSTREAM.md.
import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv


@dataclass(frozen=True)
class Links:
    # k_receive: most neighbours a robot listens to. None means no cap.
    k_receive: int | None = 2
    # Path-loss exponent eta. 2 is free space.
    path_loss_exponent: float = 2.0
    # s in dB: how gradually delivery falls off around the receiver threshold.
    fade_db: float = 2.0
    # True on real data (drops are sampled), False in imagination (attention is
    # scaled by the delivery probability).
    sample: bool = True
    # logistic: Eq. 1, proposal. gaussian: log-normal shadowing, Rappaport Sec. 4.9.
    delivery: str = "logistic"
    should_sample_imagined: bool = False
    chooser: str = "nearest"

    def imagined(self) -> "Links":
        if self.should_sample_imagined:
            return self
        return replace(self, sample=False)


def links_from_config(comm: Mapping) -> Links | None:
    # model.comm.links: perfect or realistic. Realistic needs the dense layer,
    # because only it can scale attention by the delivery probability.
    mode = str(comm.get("links", "perfect"))
    if mode == "perfect":
        return None
    if mode != "realistic":
        raise ValueError("model.comm.links must be perfect or realistic")
    delivery = str(comm.get("delivery", "logistic"))
    if delivery not in ("logistic", "gaussian"):
        raise ValueError("model.comm.delivery must be logistic or gaussian")
    chooser = str(comm.get("chooser", "nearest"))
    if chooser not in ("nearest", "learned"):
        raise ValueError("model.comm.chooser must be nearest or learned")
    if chooser == "learned" and bool(comm.get("dense", True)):
        raise ValueError("model.comm.chooser=learned needs model.comm.dense=False")
    k = comm.get("k_receive", None)
    return Links(
        k_receive=None if k is None else int(k),
        path_loss_exponent=float(comm.path_loss_exponent),
        fade_db=float(comm.fade_db),
        delivery=delivery,
        should_sample_imagined=bool(comm.get("should_sample_imagined", False)),
        chooser=chooser,
    )


def delivery_probability(
    distance: torch.Tensor,
    comm_range: float,
    path_loss_exponent: float,
    fade_db: float,
    delivery: str = "logistic",
) -> torch.Tensor:
    # Eq. 1, proposal: p = sigmoid((P0 - 10 eta log10(d / d0) - P_th) / s).
    # P_th is set to the received power at the communication range C, that is
    # P_th = P0 - 10 eta log10(C / d0), so p = 0.5 at d = C and the equation
    # reduces to p = sigmoid(-10 eta log10(d / C) / s). P0 and d0 cancel.
    ratio = distance.clamp_min(1e-6) / comm_range
    loss_db = 10.0 * path_loss_exponent * torch.log10(ratio)
    if delivery == "gaussian":
        # Rappaport Sec. 4.9: p = Phi(-10 eta log10(d / C) / sigma).
        return torch.special.ndtr(-loss_db / fade_db)
    return torch.sigmoid(-loss_db / fade_db)


def receive_cap(
    adjacency: torch.Tensor, distance: torch.Tensor, k: int | None
) -> torch.Tensor:
    # Proposal, receive capacity: each robot i keeps at most the k nearest
    # senders j among adjacency[..., i, :]. With k or fewer senders, all stay.
    if k is None:
        return adjacency
    ranked = distance.masked_fill(~adjacency, math.inf)
    rank = ranked.argsort(dim=-1).argsort(dim=-1)
    return adjacency & (rank < k)


class AgentGraph:
    # Communication graph for a batch whose first dimension holds robots world by
    # world: rows 0..N-1 are world 0, rows N..2N-1 are world 1, and so on. That is
    # the row order VmasAgents produces and the world-aligned replay sampler keeps.
    def __init__(
        self,
        positions: torch.Tensor,
        n_agents: int,
        comm_range: float,
        links: Links | None = None,
        noise: torch.Tensor | None = None,
        gumbel: torch.Tensor | None = None,
    ) -> None:
        # positions: (B, *rest, 2). "rest" is any extra axes such as time.
        # noise: optional (G, N, N) uniform numbers that decide which links are
        # delivered. Passing the same noise rebuilds the same drops (see step).
        self.n_agents = n_agents
        self.comm_range = comm_range
        self.links = links
        self.positions = positions
        # Leading shape of every feature tensor this graph will be applied to.
        self.lead = positions.shape[:-1]
        # (G, N, 2): one group per world and per time step, N robots in each.
        grouped = self.group(positions.float())
        eye = torch.eye(n_agents, dtype=torch.bool, device=positions.device)
        # (G, N, N): distance[g, i, j] between receiver i and sender j. The
        # diagonal is set to exactly 0, the edge feature GATv2Conv gives its
        # self-loops (fill_value=0.0).
        self.distance = torch.cdist(grouped, grouped).masked_fill(eye, 0.0)
        # Sec. 2.2.1, CoDreamer: an edge exists when the distance is at most C.
        # Robots never send to themselves through an edge.
        self.adjacency = (self.distance <= comm_range) & ~eye
        # Log of the attention scale per (receiver, sender). None means no
        # scaling (perfect links, or sampled drops).
        self.log_delivery = None
        self.noise = None
        self.gumbel = None
        if links is not None:
            self._apply_links(links, noise, gumbel, eye)
        # Dense attention mask: real edges plus the self-loop GATv2Conv adds.
        self.mask = self.adjacency | eye
        self._edge_index = None
        self._edge_attr = None
        self._neighbours = None

    def _apply_links(
        self,
        links: Links,
        noise: torch.Tensor | None,
        gumbel: torch.Tensor | None,
        eye: torch.Tensor,
    ) -> None:
        delivery = delivery_probability(
            self.distance,
            self.comm_range,
            links.path_loss_exponent,
            links.fade_db,
            links.delivery,
        )
        if links.sample:
            # Real data: each in-range link is delivered with probability p.
            if noise is None:
                noise = torch.rand_like(delivery)
            self.noise = noise
            self.adjacency = self.adjacency & (noise < delivery)
        else:
            # Imagination: p scales the attention weights. Adding log p to the
            # score before the softmax gives alpha_ij proportional to
            # p_ij exp(e_ij). The self-loop always arrives, so its log is 0.
            self.log_delivery = torch.log(delivery).masked_fill(eye, 0.0)
        if links.chooser == "learned":
            if gumbel is None:
                uniform = torch.rand_like(delivery).clamp(1e-9, 1.0 - 1e-9)
                gumbel = -torch.log(-torch.log(uniform))
            self.gumbel = gumbel
            return
        self.adjacency = receive_cap(self.adjacency, self.distance, links.k_receive)

    def step(self, index: int) -> "AgentGraph":
        # The graph of time step `index` for a graph whose lead is (B, T). Uses
        # the same drop noise, so it holds exactly the same delivered links.
        worlds = self.lead[0] // self.n_agents

        def at_step(x: torch.Tensor | None) -> torch.Tensor | None:
            if x is None:
                return None
            return x.reshape(worlds, self.lead[1], *x.shape[1:])[:, index]

        return AgentGraph(
            self.positions[:, index],
            self.n_agents,
            self.comm_range,
            self.links,
            at_step(self.noise),
            at_step(self.gumbel),
        )

    @property
    def capacity(self) -> int:
        k = None if self.links is None else self.links.k_receive
        return self.n_agents - 1 if k is None else min(k, self.n_agents - 1)

    @property
    def neighbours(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._neighbours is None:
            nearest = self.distance.masked_fill(~self.adjacency, math.inf)
            _, senders = nearest.topk(self.capacity, dim=-1, largest=False)
            self._neighbours = (senders, self.adjacency.gather(-1, senders), None)
        return self._neighbours

    def choose(
        self,
        scores: torch.Tensor,
        k: int | None,
        temperature: torch.Tensor,
        should_explore: bool,
    ) -> "AgentGraph":
        # Gumbel top-k (Kool et al. 2019) over delivered senders, with a
        # straight-through weight (Bengio et al. 2013).
        key = scores.float() / temperature
        if should_explore and self.gumbel is not None:
            key = key + self.gumbel
        key = key.masked_fill(~self.adjacency, -1e4)
        capacity = self.n_agents - 1 if k is None else min(k, self.n_agents - 1)
        _, senders = key.topk(capacity, dim=-1)
        is_kept = self.adjacency.gather(-1, senders)
        soft = torch.softmax(key, dim=-1).gather(-1, senders)
        chosen = copy.copy(self)
        chosen.adjacency = torch.zeros_like(self.adjacency).scatter(
            -1, senders, is_kept
        )
        eye = torch.eye(self.n_agents, dtype=torch.bool, device=senders.device)
        chosen.mask = chosen.adjacency | eye
        chosen._edge_index = None
        chosen._edge_attr = None
        chosen._neighbours = (senders, is_kept, 1.0 + soft - soft.detach())
        return chosen

    def imagined(self) -> "AgentGraph":
        # The same positions with imagination links: no sampled drops, attention
        # scaled by the delivery probability, same receive cap.
        links = None if self.links is None else self.links.imagined()
        return AgentGraph(self.positions, self.n_agents, self.comm_range, links)

    def _edges(self) -> None:
        # Sparse edge list for the PyG path, built only when asked for, because
        # nonzero() makes the GPU wait for the CPU to learn the edge count.
        if self._edge_index is None:
            group, receiver, sender = self.adjacency.nonzero(as_tuple=True)
            # Turn (group, robot) pairs into flat node numbers, so all groups
            # form one big disconnected graph processed in a single call.
            offset = group * self.n_agents
            # PyG convention: row 0 holds senders, row 1 holds receivers.
            self._edge_index = torch.stack([sender + offset, receiver + offset])
            # Sec. 2.2.1, CoDreamer: the edge feature is the distance.
            self._edge_attr = self.distance[group, receiver, sender].unsqueeze(-1)

    @property
    def edge_index(self) -> torch.Tensor:
        self._edges()
        return self._edge_index

    @edge_index.setter
    def edge_index(self, value: torch.Tensor) -> None:
        # Link models (for example keep_edges in co_imaginer/evaluation.py) drop
        # edges by assigning a smaller edge list. The dense mask is rebuilt
        # from it, so the dense layer sees exactly the same dropped links as
        # the sparse one. New tensors are assigned, so a copy.copy of a graph
        # can drop edges without changing the original.
        self._edges()
        self._edge_index = value
        group = value[1] // self.n_agents
        adjacency = torch.zeros_like(self.adjacency)
        adjacency[group, value[1] % self.n_agents, value[0] % self.n_agents] = True
        self.adjacency = adjacency
        eye = torch.eye(self.n_agents, dtype=torch.bool, device=value.device)
        self.mask = adjacency | eye

    @property
    def edge_attr(self) -> torch.Tensor:
        self._edges()
        return self._edge_attr

    @edge_attr.setter
    def edge_attr(self, value: torch.Tensor) -> None:
        # Only the sparse path reads edge_attr. The dense path always uses the
        # distance itself, which is what edge_attr holds for every kept edge.
        self._edges()
        self._edge_attr = value

    def group(self, x: torch.Tensor) -> torch.Tensor:
        # (B, *rest, F) -> (worlds, N, R, F) -> (worlds, R, N, F) -> (G, N, F),
        # where R is the product of the rest axes and G = worlds * R.
        worlds = x.shape[0] // self.n_agents
        x = x.reshape(worlds, self.n_agents, -1, x.shape[-1]).transpose(1, 2)
        return x.reshape(-1, self.n_agents, x.shape[-1])

    def ungroup(self, x: torch.Tensor) -> torch.Tensor:
        # Exact inverse of group: (G, N, F) or (G * N, F) -> (B, *rest, F).
        worlds = self.lead[0] // self.n_agents
        x = x.reshape(worlds, -1, self.n_agents, x.shape[-1]).transpose(1, 2)
        return x.reshape(*self.lead, x.shape[-1])

    def repeat_steps(self, steps: int) -> "AgentGraph":
        # Same edges copied over a new trailing time axis. Used for imagination,
        # where CoDreamer keeps the starting graph for every imagined step.
        return AgentGraph.stack_steps([self] * steps)

    @staticmethod
    def stack_steps(graphs: list["AgentGraph"]) -> "AgentGraph":
        def stack(values: list[torch.Tensor | None]) -> torch.Tensor | None:
            if values[0] is None:
                return None
            return torch.stack(values, 1).flatten(0, 1)

        stacked = copy.copy(graphs[0])
        stacked.positions = torch.stack([g.positions for g in graphs], -2)
        stacked.lead = stacked.positions.shape[:-1]
        for name in ("distance", "adjacency", "mask", "log_delivery"):
            setattr(stacked, name, stack([getattr(g, name) for g in graphs]))
        stacked.noise = None
        stacked.gumbel = None
        stacked._edge_index = None
        stacked._edge_attr = None
        parts = zip(*(g.neighbours for g in graphs))
        stacked._neighbours = tuple(stack(list(part)) for part in parts)
        return stacked


class GraphLayer(nn.Module):
    # One round of GATv2 message passing between robots in the same world.
    def __init__(self, in_dim: int, units: int, heads: int, dense: bool = True) -> None:
        super().__init__()
        # Brody et al. 2022, GATv2. Each head produces units // heads numbers and
        # the heads are concatenated, so the message is `units` wide. Averaging
        # full-width heads instead made every layer about 5M parameters on the
        # 2,560-wide Dreamer state. edge_dim=1 feeds the distance into the
        # attention score. Self-loops get distance 0.
        if units % heads:
            raise ValueError("units must be divisible by heads")
        # The PyG module holds the weights for both paths, so parameter names,
        # initialisation and saved checkpoints do not depend on `dense`.
        self.conv = GATv2Conv(
            in_dim,
            units // heads,
            heads=heads,
            concat=True,
            edge_dim=1,
            add_self_loops=True,
            fill_value=0.0,
        )
        self.dense = dense
        # Sec. 2.2.2, CoDreamer: the layer output is joined to the original node
        # features, so downstream layers see [own features, received message].
        self.out_dim = in_dim + units

    def _dense_conv(self, nodes: torch.Tensor, graph: AgentGraph) -> torch.Tensor:
        # nodes (G, N, F) -> messages (G, N, H * C). Same steps as
        # GATv2Conv.forward and GATv2Conv.edge_update, on a full N x N grid.
        conv = self.conv
        heads, channels = conv.heads, conv.out_channels
        groups, n_agents, _ = nodes.shape
        # Brody et al. 2022, Eq. 7: x_l is the sender projection, x_r the
        # receiver projection. (G, N, H, C) each.
        x_l = conv.lin_l(nodes).view(groups, n_agents, heads, channels)
        x_r = conv.lin_r(nodes).view(groups, n_agents, heads, channels)
        # Edge feature projection of the distance, no bias. (G, N, N, H, C).
        distance = graph.distance.to(x_l.dtype).unsqueeze(-1)
        edge = conv.lin_edge(distance)
        edge = edge.view(groups, n_agents, n_agents, heads, channels)
        # score[g, i, j, h] for receiver i and sender j:
        # att . LeakyReLU(x_r[i] + x_l[j] + edge[i, j]).
        hidden = x_r.unsqueeze(2) + x_l.unsqueeze(1) + edge
        hidden = F.leaky_relu(hidden, conv.negative_slope)
        score = (hidden * conv.att.view(1, 1, 1, heads, channels)).sum(-1)
        # The softmax runs in at least float32, also under bf16 autocast.
        precise = torch.promote_types(score.dtype, torch.float32)
        score = score.to(precise)
        if graph.log_delivery is not None:
            # Realistic links in imagination: alpha_ij proportional to p_ij exp(e_ij).
            score = score + graph.log_delivery.to(precise).unsqueeze(-1)
        # Softmax over senders j that are in range of i, plus i itself. The
        # self-loop guarantees every row has at least one allowed sender.
        score = score.masked_fill(~graph.mask.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(score, dim=2).to(x_l.dtype)
        alpha = F.dropout(alpha, p=conv.dropout, training=self.training)
        # Weighted sum of sender projections (G, N, H, C), heads concatenated.
        out = torch.einsum("gijh,gjhc->gihc", alpha, x_l)
        out = out.reshape(groups, n_agents, heads * channels)
        if conv.bias is not None:
            out = out + conv.bias
        return out

    def _gather_conv(self, nodes: torch.Tensor, graph: AgentGraph) -> torch.Tensor:
        conv = self.conv
        heads, channels = conv.heads, conv.out_channels
        groups, n_agents, _ = nodes.shape
        senders, is_kept, weight = graph.neighbours
        own = torch.arange(n_agents, device=nodes.device).view(1, n_agents, 1)
        index = torch.cat([own.expand(groups, n_agents, 1), senders], -1)
        is_own = torch.ones(groups, n_agents, 1, dtype=torch.bool, device=nodes.device)
        is_open = torch.cat([is_own, is_kept], -1)
        slots = index.shape[-1]
        x_l = conv.lin_l(nodes).view(groups, n_agents, heads, channels)
        x_r = conv.lin_r(nodes).view(groups, n_agents, heads, channels)
        rows = torch.arange(groups, device=nodes.device).view(groups, 1, 1)
        x_j = x_l[rows, index]
        distance = graph.distance.gather(-1, index).to(x_l.dtype).unsqueeze(-1)
        edge = conv.lin_edge(distance).view(groups, n_agents, slots, heads, channels)
        # Brody et al. 2022, Eq. 7.
        hidden = F.leaky_relu(x_r.unsqueeze(2) + x_j + edge, conv.negative_slope)
        score = (hidden * conv.att.view(1, 1, 1, heads, channels)).sum(-1)
        precise = torch.promote_types(score.dtype, torch.float32)
        score = score.to(precise)
        if graph.log_delivery is not None:
            log_delivery = graph.log_delivery.gather(-1, index).to(precise)
            score = score + log_delivery.unsqueeze(-1)
        score = score.masked_fill(~is_open.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(score, dim=2)
        if weight is not None:
            own_weight = is_own.to(weight.dtype)
            alpha = alpha * torch.cat([own_weight, weight], -1).unsqueeze(-1)
        alpha = F.dropout(alpha.to(x_l.dtype), p=conv.dropout, training=self.training)
        out = torch.einsum("gikh,gikhc->gihc", alpha, x_j)
        out = out.reshape(groups, n_agents, heads * channels)
        if conv.bias is not None:
            out = out + conv.bias
        return out

    def forward(self, x: torch.Tensor, graph: AgentGraph) -> torch.Tensor:
        # x may arrive flattened, for example (B*T, F) during imagination.
        # Reshape it to the graph's leading shape first, and restore it at the end.
        shape = x.shape
        x = x.reshape(*graph.lead, shape[-1])
        nodes = graph.group(x)
        if self.dense:
            messages = self._dense_conv(nodes, graph)
        else:
            messages = self._gather_conv(nodes, graph)
        messages = graph.ungroup(messages).to(x.dtype)
        return torch.cat([x, messages], -1).reshape(*shape[:-1], self.out_dim)


class NeighbourChooser(nn.Module):
    # Learned receive cap: score_ij = q(h_i) . k(h_j) / sqrt(units), Vaswani et al. 2017.
    def __init__(
        self,
        in_dim: int,
        units: int,
        temperature_start: float,
        temperature_end: float,
        anneal_updates: int,
    ) -> None:
        super().__init__()
        self.query = nn.Linear(in_dim, units)
        self.key = nn.Linear(in_dim, units)
        self.scale = 1.0 / math.sqrt(units)
        self.temperature_start = temperature_start
        self.temperature_end = temperature_end
        self.anneal_updates = anneal_updates
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("temperature", torch.tensor(float(temperature_start)))

    def anneal(self) -> None:
        self.updates += 1
        progress = (self.updates.float() / self.anneal_updates).clamp(max=1.0)
        span = self.temperature_end - self.temperature_start
        self.temperature.copy_(self.temperature_start + span * progress)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        query = self.query(nodes)
        key = self.key(nodes)
        return query @ key.transpose(-1, -2) * self.scale
