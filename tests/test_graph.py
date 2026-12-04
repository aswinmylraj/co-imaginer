import copy

import pytest
import torch
from omegaconf import OmegaConf

from co_imaginer.graph import (
    AgentGraph,
    GraphLayer,
    Links,
    NeighbourChooser,
    delivery_probability,
    links_from_config,
    receive_cap,
)

# Tests for co_imaginer/graph.py: edges stay inside a world, and messages
# never leak from one VMAS world to another.


# Two worlds of two robots each. Rows 0-1 are world 0, rows 2-3 are world 1.
@pytest.mark.parametrize(
    ("positions", "comm_range", "expected_edges"),
    [
        # Both pairs within range: edges both ways inside each world only.
        (
            [[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.3, 0.0]],
            0.5,
            [(0, 1), (1, 0), (2, 3), (3, 2)],
        ),
        # World 1 pair out of range: only world 0 edges remain.
        (
            [[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.9, 0.0]],
            0.5,
            [(0, 1), (1, 0)],
        ),
        # Robots of different worlds share positions but must never connect.
        (
            [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            0.5,
            [],
        ),
    ],
)
def test_agent_graph(positions, comm_range, expected_edges):
    graph = AgentGraph(torch.tensor(positions), 2, comm_range)
    edges = sorted(map(tuple, graph.edge_index.t().tolist()))
    assert edges == expected_edges
    assert graph.edge_attr.shape == (len(expected_edges), 1)


# Lead shapes: one step (B,), a time axis (B, T), and imagination (B, T, H),
# for both the dense path and the gathered path, with perfect links, sampled
# realistic links and imagination realistic links.
@pytest.mark.parametrize(
    ("lead", "dense", "links"),
    [
        ((8,), True, None),
        ((8, 3), True, None),
        ((8, 3, 2), True, None),
        ((8, 3), False, None),
        ((8, 3), True, Links()),
        ((8, 3, 2), True, Links(sample=False)),
        ((8, 3), False, Links()),
        ((8, 3), False, Links(sample=False)),
    ],
)
def test_graph_layer(lead, dense, links):
    torch.manual_seed(0)
    positions = torch.rand(*lead, 2)
    graph = AgentGraph(positions, 4, 0.5, links)
    layer = GraphLayer(6, 8, 4, dense)
    x = torch.randn(*lead, 6)
    y = layer(x, graph)
    assert y.shape == (*lead, 14)
    # Own features pass through unchanged in front of the message.
    assert torch.equal(y[..., :6], x)
    # Changing world 1 (rows 4-7) must leave world 0 (rows 0-3) untouched.
    changed = x.clone()
    changed[4:] += 10.0
    assert torch.equal(layer(changed, graph)[:4], y[:4])
    explanation = torch._dynamo.explain(
        lambda x, positions: layer(x, AgentGraph(positions, 4, 0.5, links))
    )(x, positions)
    assert explanation.graph_break_count == 0


# The dense GATv2 must match torch_geometric's GATv2Conv on the same weights:
# robots far apart (only self-loops), all in range, and a mix, over several
# lead shapes and robot counts. With imagination links whose fade is so steep
# that every in-range edge has p = 1 (fade_db 1e-3), the attention scale must
# change nothing, so the scaled dense layer still matches the perfect sparse one.
# Those cases keep robots within 0.3 of each other, well inside C.
@pytest.mark.parametrize(
    ("lead", "n_agents", "comm_range", "spread", "fade_db"),
    [
        ((8,), 4, 0.5, 1.0, None),
        ((8, 3), 4, 0.5, 1.0, None),
        ((16, 5), 8, 0.5, 1.0, None),
        ((8, 3), 4, 0.01, 1.0, None),
        ((8, 3), 4, 5.0, 1.0, None),
        ((8, 3), 4, 0.5, 0.3, 1e-3),
        ((16, 5), 8, 0.5, 0.3, 1e-3),
    ],
)
def test_dense_conv(lead, n_agents, comm_range, spread, fade_db):
    torch.manual_seed(0)
    positions = torch.rand(*lead, 2, dtype=torch.float64) * spread
    graph = AgentGraph(positions, n_agents, comm_range)
    scaled = graph
    if fade_db is not None:
        links = Links(k_receive=None, fade_db=fade_db, sample=False)
        scaled = AgentGraph(positions, n_agents, comm_range, links)
    layer = GraphLayer(6, 8, 4, dense=True).double()
    nodes = graph.group(torch.randn(*lead, 6, dtype=torch.float64))
    nodes.requires_grad_(True)
    dense = layer._dense_conv(nodes, scaled)
    sparse = layer.conv(
        nodes.reshape(-1, 6), graph.edge_index, graph.edge_attr.double()
    ).view_as(dense)
    torch.testing.assert_close(dense, sparse)
    # Gradients reach the inputs and every weight identically on both paths.
    weights = [nodes, *layer.parameters()]
    grad_dense = torch.autograd.grad(dense.square().sum(), weights)
    grad_sparse = torch.autograd.grad(sparse.square().sum(), weights)
    for a, b in zip(grad_dense, grad_sparse):
        torch.testing.assert_close(a, b)


# Dropping edges by assigning a smaller edge list (how link models such as
# keep_edges in co_imaginer/evaluation.py work) must change the dense layer
# exactly as it changes the sparse one, and leave the original graph intact.
@pytest.mark.parametrize("keep_every", [1, 2, 3, 1000])
def test_edge_index(keep_every):
    torch.manual_seed(0)
    graph = AgentGraph(torch.rand(8, 3, 2) * 0.6, 4, 0.5)
    original_mask = graph.mask.clone()
    kept = copy.copy(graph)
    keep = torch.arange(graph.edge_index.shape[1]) % keep_every == 0
    kept.edge_index = graph.edge_index[:, keep]
    kept.edge_attr = graph.edge_attr[keep]
    assert int(kept.adjacency.sum()) == int(keep.sum())
    assert torch.equal(graph.mask, original_mask)
    layer = GraphLayer(6, 8, 4).double()
    nodes = kept.group(torch.randn(8, 3, 6, dtype=torch.float64))
    dense = layer._dense_conv(nodes, kept)
    sparse = layer.conv(
        nodes.reshape(-1, 6), kept.edge_index, kept.edge_attr.double()
    ).view_as(dense)
    torch.testing.assert_close(dense, sparse)


# PLAN.md item 9: delivery probability is 0.5 at distance C and above 0.95 at
# C / 2, and falls with distance, for C = 0.5 and 1. The gaussian curve with
# sigma 3.6 dB has about the spread of the logistic one with s = 2 dB.
@pytest.mark.parametrize(
    ("fraction", "low", "high"),
    [(1.0, 0.5, 0.5), (0.5, 0.95, 1.0), (0.0, 1.0, 1.0), (2.0, 0.0, 0.05)],
)
@pytest.mark.parametrize("comm_range", [0.5, 1.0])
@pytest.mark.parametrize(
    ("delivery", "fade_db"), [("logistic", 2.0), ("gaussian", 3.6)]
)
def test_delivery_probability(fraction, low, high, comm_range, delivery, fade_db):
    distance = torch.tensor([fraction * comm_range])
    p = float(delivery_probability(distance, comm_range, 2.0, fade_db, delivery))
    assert low - 1e-6 <= p <= high + 1e-6
    nearer = delivery_probability(distance * 0.9, comm_range, 2.0, fade_db, delivery)
    assert float(nearer) >= p


# PLAN.md item 9: with k or fewer neighbours, all are kept. With more than k,
# exactly k are kept, and they are the nearest ones. None means no cap.
@pytest.mark.parametrize(
    ("distances", "k", "expected"),
    [
        ([0.1, 0.2, 0.3], 3, [True, True, True]),
        ([0.1, 0.2, 0.3], 5, [True, True, True]),
        ([0.3, 0.1, 0.2], 2, [False, True, True]),
        ([0.3, 0.1, 0.2], 1, [False, True, False]),
        ([0.3, 0.1, 0.2], None, [True, True, True]),
        ([0.1, 9.0, 0.2], 2, [True, False, True]),
    ],
)
def test_receive_cap(distances, k, expected):
    distance = torch.tensor([[distances]])
    adjacency = distance < 1.0
    kept = receive_cap(adjacency, distance, k)
    assert kept[0, 0].tolist() == expected


@pytest.mark.parametrize(
    ("comm", "expected"),
    [
        ({"links": "perfect"}, None),
        ({}, None),
        (
            {"links": "realistic", "k_receive": 2, "path_loss_exponent": 3.0},
            Links(2, 3.0, 2.0),
        ),
        ({"links": "realistic", "k_receive": None}, Links(None, 2.0, 2.0)),
        ({"links": "lossy"}, ValueError),
        (
            {"links": "realistic", "dense": False, "chooser": "learned"},
            Links(2, chooser="learned"),
        ),
        (
            {"links": "realistic", "delivery": "gaussian"},
            Links(2, delivery="gaussian"),
        ),
        (
            {"links": "realistic", "should_sample_imagined": True},
            Links(2, should_sample_imagined=True),
        ),
        ({"links": "realistic", "chooser": "learned"}, ValueError),
        ({"links": "realistic", "chooser": "random"}, ValueError),
        ({"links": "realistic", "delivery": "rayleigh"}, ValueError),
    ],
)
def test_links_from_config(comm, expected):
    base = {"k_receive": 2, "path_loss_exponent": 2.0, "fade_db": 2.0}
    comm = OmegaConf.create({**base, **comm})
    if expected is ValueError:
        with pytest.raises(ValueError):
            links_from_config(comm)
    else:
        assert links_from_config(comm) == expected


# Realistic links on a 4-robot world where every robot is in range of every
# other. Sampled links: no robot hears more than k, drops only remove edges.
# Imagination links: same cap, no drops, and the attention scale is p.
@pytest.mark.parametrize(
    ("sample", "k", "chooser"),
    [
        (True, 2, "nearest"),
        (True, None, "nearest"),
        (False, 2, "nearest"),
        (False, 1, "nearest"),
        (True, 1, "learned"),
    ],
)
def test_apply_links(sample, k, chooser):
    torch.manual_seed(0)
    positions = torch.rand(64, 2) * 0.3
    perfect = AgentGraph(positions, 4, 0.5)
    links = Links(k_receive=k, sample=sample, chooser=chooser)
    graph = AgentGraph(positions, 4, 0.5, links)
    assert not (graph.adjacency & ~perfect.adjacency).any()
    assert (graph.gumbel is not None) == (chooser == "learned")
    if chooser == "learned":
        assert int(graph.adjacency.sum(-1).max()) > k
    elif k is not None:
        assert int(graph.adjacency.sum(-1).max()) <= k
    if sample:
        assert graph.log_delivery is None
        assert graph.adjacency.sum() < perfect.adjacency.sum()
    else:
        expected = receive_cap(perfect.adjacency, perfect.distance, k)
        assert torch.equal(graph.adjacency, expected)
        p = delivery_probability(perfect.distance, 0.5, 2.0, 2.0)
        edges = graph.adjacency
        torch.testing.assert_close(graph.log_delivery[edges], p.log()[edges])
        assert torch.equal(
            graph.log_delivery.diagonal(dim1=1, dim2=2).abs().sum(), torch.tensor(0.0)
        )


# A graph with lead (B, T) split into steps keeps exactly the same sampled
# drops at every step, so the posterior and the heads see the same links.
@pytest.mark.parametrize(
    ("steps", "sample", "chooser"),
    [
        (3, True, "nearest"),
        (5, True, "nearest"),
        (3, False, "nearest"),
        (3, True, "learned"),
    ],
)
def test_step(steps, sample, chooser):
    torch.manual_seed(0)
    positions = torch.rand(8, steps, 2) * 0.6
    links = Links(k_receive=None, sample=sample, chooser=chooser)
    graph = AgentGraph(positions, 4, 0.5, links)
    adjacency = graph.adjacency.reshape(2, steps, 4, 4)
    for i in range(steps):
        step = graph.step(i)
        assert step.lead == (8,)
        assert torch.equal(step.adjacency, adjacency[:, i])
        if chooser == "learned":
            assert torch.equal(step.gumbel, graph.gumbel.reshape(2, steps, 4, 4)[:, i])


# The imagination version keeps positions and the cap but drops no links, and
# a perfect graph stays perfect.
@pytest.mark.parametrize(
    "links",
    [None, Links(), Links(k_receive=1), Links(should_sample_imagined=True)],
)
def test_imagined(links):
    torch.manual_seed(0)
    graph = AgentGraph(torch.rand(8, 2) * 0.4, 4, 0.5, links)
    imagined = graph.imagined()
    assert torch.equal(imagined.positions, graph.positions)
    if links is None:
        assert imagined.links is None and imagined.log_delivery is None
    elif links.should_sample_imagined:
        assert imagined.links == links and imagined.log_delivery is None
    else:
        assert imagined.links == Links(links.k_receive, sample=False)
        assert imagined.log_delivery is not None
        assert imagined.repeat_steps(3).links == imagined.links


@pytest.mark.parametrize(
    ("n_agents", "links"),
    [
        (4, None),
        (8, None),
        (8, Links(k_receive=2)),
        (8, Links(k_receive=3, sample=False)),
        (8, Links(k_receive=None, sample=False)),
        (1, None),
    ],
)
def test_gather_conv(n_agents, links):
    torch.manual_seed(0)
    positions = torch.rand(n_agents * 4, 3, 2, dtype=torch.float64) * 0.6
    graph = AgentGraph(positions, n_agents, 0.5, links)
    layer = GraphLayer(6, 8, 4, dense=False).double()
    nodes = graph.group(torch.randn(n_agents * 4, 3, 6, dtype=torch.float64))
    nodes.requires_grad_(True)
    gathered = layer._gather_conv(nodes, graph)
    dense = layer._dense_conv(nodes, graph)
    torch.testing.assert_close(gathered, dense)
    weights = [nodes, *layer.parameters()]
    grad_gathered = torch.autograd.grad(gathered.square().sum(), weights)
    grad_dense = torch.autograd.grad(dense.square().sum(), weights)
    for a, b in zip(grad_gathered, grad_dense):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    ("k", "should_explore"), [(1, False), (2, False), (2, True), (None, False)]
)
def test_choose(k, should_explore):
    torch.manual_seed(0)
    positions = torch.rand(16, 2, dtype=torch.float64) * 0.4
    links = Links(k_receive=k, sample=False, chooser="learned")
    graph = AgentGraph(positions, 8, 0.5, links)
    scores = torch.randn(2, 8, 8, dtype=torch.float64, requires_grad=True)
    chosen = graph.choose(scores, k, torch.tensor(1.0), should_explore)
    assert not (chosen.adjacency & ~graph.adjacency).any()
    if k is not None:
        assert int(chosen.adjacency.sum(-1).max()) <= k
    if not should_explore:
        best = (
            scores.detach()
            .masked_fill(~graph.adjacency, -1e4)
            .topk(chosen.capacity, -1)
        )
        expected = torch.zeros_like(graph.adjacency).scatter(-1, best.indices, True)
        assert torch.equal(chosen.adjacency, expected & graph.adjacency)
    plain = copy.copy(chosen)
    plain._neighbours = None
    layer = GraphLayer(6, 8, 4, dense=False).double()
    nodes = graph.group(torch.randn(16, 6, dtype=torch.float64))
    messages = layer._gather_conv(nodes, chosen)
    torch.testing.assert_close(messages, layer._gather_conv(nodes, plain))
    (grad,) = torch.autograd.grad(messages.square().sum(), scores)
    assert grad.abs().sum() > 0


@pytest.mark.parametrize("steps", [1, 3])
def test_stack_steps(steps):
    torch.manual_seed(0)
    positions = torch.rand(8, steps, 2) * 0.6
    links = Links(k_receive=1, sample=False)
    graphs = [AgentGraph(positions[:, i], 4, 0.5, links) for i in range(steps)]
    stacked = AgentGraph.stack_steps(graphs)
    whole = AgentGraph(positions, 4, 0.5, links)
    assert stacked.lead == (8, steps)
    for name in ("distance", "adjacency", "mask", "log_delivery"):
        assert torch.equal(getattr(stacked, name), getattr(whole, name))
    for a, b in zip(stacked.neighbours, whole.neighbours):
        assert (a is None and b is None) or torch.equal(a, b)


@pytest.mark.parametrize(
    ("updates", "expected"), [(0, 5.0), (5, 2.75), (10, 0.5), (20, 0.5)]
)
def test_anneal(updates, expected):
    chooser = NeighbourChooser(4, 2, 5.0, 0.5, 10)
    for _ in range(updates):
        chooser.anneal()
    assert float(chooser.temperature) == pytest.approx(expected)
