import sys
from pathlib import Path

import av
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_grid import tile
from render_video import SeparateRng, write_video


@pytest.mark.parametrize(("height", "width", "count"), [(64, 48, 5), (65, 49, 3)])
def test_write_video(tmp_path, height, width, count):
    frames = [np.full((height, width, 3), i * 40, dtype=np.uint8) for i in range(count)]
    path = tmp_path / "video.mp4"
    write_video(frames, path, 10)
    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == count
    assert (decoded[0].height, decoded[0].width) == (
        height - height % 2,
        width - width % 2,
    )


@pytest.mark.parametrize(
    ("count", "columns", "shape"),
    [(7, 4, (4, 8, 3)), (4, 4, (2, 8, 3)), (1, 3, (2, 6, 3))],
)
def test_tile(count, columns, shape):
    panels = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(count)]
    grid = tile(panels, columns)
    assert grid.shape == shape
    assert grid[0, 0, 0] == 0
    assert grid[-1, -1, 0] == (count - 1 if count % columns == 0 else 255)
    assert grid[0, 2 * (columns - 1), 0] == (columns - 1 if count >= columns else 255)


@pytest.mark.parametrize("calls", [1, 3])
def test_separate_rng(calls):
    torch.manual_seed(0)
    expected = torch.rand(4)
    torch.manual_seed(0)
    rng = SeparateRng(7, "cpu")
    inside = [rng(torch.rand, 2) for _ in range(calls)]
    assert torch.equal(torch.rand(4), expected)
    torch.manual_seed(7)
    assert torch.equal(torch.cat(inside), torch.rand(2 * calls))
