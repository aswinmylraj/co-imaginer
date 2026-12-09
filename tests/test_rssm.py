import pytest
import torch
from omegaconf import OmegaConf
from rssm import RSSM

from co_imaginer.graph import AgentGraph, Links

# Tests for the CoDreamer switch in third_party/r2dreamer/rssm.py.

RSSM_CONFIG = OmegaConf.create(
    {
        "stoch": 4,
        "deter": 16,
        "hidden": 8,
        "discrete": 4,
        "act": "SiLU",
        "unimix_ratio": 0.01,
        "initial": "learned",
        "device": "cpu",
        "obs_layers": 1,
        "img_layers": 1,
        "dyn_layers": 1,
        "blocks": 2,
    }
)


def _comm(enabled, links="perfect"):
    is_learned = links == "learned"
    return OmegaConf.create(
        {
            "enabled": enabled,
            "n_agents": 2,
            "comm_range": 0.5,
            "heads": 2,
            "units": 4,
            "dense": not is_learned,
            "links": "realistic" if is_learned else links,
            "chooser": "learned" if is_learned else "nearest",
            "k_receive": 2,
            "path_loss_exponent": 2.0,
            "fade_db": 2.0,
            "chooser_units": 4,
            "temperature_start": 5.0,
            "temperature_end": 0.5,
            "anneal_updates": 10,
        }
    )


@pytest.mark.parametrize(
    ("enabled", "links"),
    [
        (False, "perfect"),
        (True, "perfect"),
        (False, "realistic"),
        (True, "realistic"),
        (True, "learned"),
    ],
)
def test_graph(enabled, links):
    torch.manual_seed(0)
    model = RSSM(RSSM_CONFIG, 6, 2, comm=_comm(enabled, links))
    graph = model.graph(torch.zeros(4, 2))
    if enabled:
        # Real-data graphs sample drops. Imagination graphs scale attention.
        expected = {
            "perfect": None,
            "realistic": Links(2),
            "learned": Links(2, chooser="learned"),
        }
        assert graph.links == expected[links]
        imagined = model.graph(torch.zeros(4, 2), imagined=True)
        assert (imagined.log_delivery is not None) == (links != "perfect")
    if not enabled:
        # Switch off: no graph, and weights identical to the original IDreamer RSSM.
        assert graph is None
        torch.manual_seed(0)
        original = RSSM(RSSM_CONFIG, 6, 2)
        assert model.state_dict().keys() == original.state_dict().keys()
        for key, value in original.state_dict().items():
            assert torch.equal(model.state_dict()[key], value)
    else:
        assert isinstance(graph, AgentGraph)
        # A posterior step with messages runs and keeps the usual output shapes.
        stoch, deter = model.initial(4)
        stoch, deter, _ = model.obs_step(
            stoch,
            deter,
            torch.zeros(4, 2),
            torch.zeros(4, 6),
            torch.zeros(4, dtype=torch.bool),
            graph,
        )
        assert stoch.shape == (4, 4, 4)
        assert deter.shape == (4, 16)


# Imagination never samples drops, so realistic links keep every in-range
# edge (2 robots per world, below the cap k = 2) and only scale attention.
@pytest.mark.parametrize(
    ("positions", "expected_edges", "links"),
    [
        ([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.3, 0.0]], 4, "perfect"),
        ([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.9, 0.0]], 2, "perfect"),
        ([[0.0, 0.0], [0.9, 0.0], [0.0, 0.0], [0.9, 0.0]], 0, "perfect"),
        ([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.3, 0.0]], 4, "realistic"),
        ([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.9, 0.0]], 2, "realistic"),
        ([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.9, 0.0]], 2, "learned"),
    ],
)
def test_img_step_rebuilt(positions, expected_edges, links):
    torch.manual_seed(0)
    model = RSSM(RSSM_CONFIG, 6, 2, comm=_comm(True, links))
    stoch, deter = model.initial(4)
    located = []

    def locate(new_deter):
        located.append(new_deter)
        return torch.tensor(positions)

    stoch, deter, graph = model.img_step_rebuilt(
        stoch, deter, torch.ones(4, 2), locate, (4,)
    )
    assert torch.equal(located[0], deter)
    assert graph.edge_index.shape[1] == expected_edges
    assert (graph.log_delivery is not None) == (links != "perfect")
    assert (graph._neighbours is not None) == (links == "learned")
    assert stoch.shape == (4, 4, 4)


@pytest.mark.parametrize("links", ["perfect", "realistic"])
def test_imagined(links):
    model = RSSM(RSSM_CONFIG, 6, 2, comm=_comm(True, links))
    assert model.imagined(None) is None
    graph = model.graph(torch.rand(4, 3, 2) * 0.4)
    imagined = model.imagined(graph)
    assert torch.equal(imagined.positions, graph.positions)
    assert imagined.noise is None
    assert (imagined.log_delivery is not None) == (links == "realistic")


# Passing the replayed (B, T) graph to observe gives the posterior the same
# links as the heads. With perfect links that changes nothing at all.
@pytest.mark.parametrize(
    ("links", "steps"),
    [("perfect", 3), ("realistic", 3), ("realistic", 1), ("learned", 3)],
)
def test_observe(links, steps):
    model = RSSM(RSSM_CONFIG, 6, 2, comm=_comm(True, links))
    positions = torch.rand(4, steps, 2) * 0.6
    inputs = (
        torch.randn(4, steps, 6),
        torch.randn(4, steps, 2),
        model.initial(4),
        torch.zeros(4, steps, dtype=torch.bool),
        positions,
    )
    graph = model.graph(positions)
    torch.manual_seed(0)
    with_graph = model.observe(*inputs, graph)
    torch.manual_seed(0)
    again = model.observe(*inputs, graph)
    for a, b in zip(with_graph, again):
        assert torch.equal(a, b)
        assert a.shape[:2] == (4, steps)
    if links == "perfect":
        torch.manual_seed(0)
        without = model.observe(*inputs)
        for a, b in zip(with_graph, without):
            assert torch.equal(a, b)


@pytest.mark.parametrize("links", ["perfect", "realistic", "learned"])
def test_choose(links):
    torch.manual_seed(0)
    model = RSSM(RSSM_CONFIG, 6, 2, comm=_comm(True, links))
    assert model.choose(None, torch.zeros(4, 16)) is None
    graph = model.graph(torch.rand(4, 3, 2) * 0.4)
    chosen = model.choose(graph, torch.randn(4, 3, 16))
    assert (chosen is graph) == (links != "learned")
    if links == "learned":
        assert chosen._neighbours[2] is not None
