import sys
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_video import write_video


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
