import numpy as np
import pytest
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast
from pitch_replay.extract.homography import project


@pytest.fixture
def broadcast(tmp_path):
    clip = synthetic_clip(2, fps=10)
    path = tmp_path / "fake.mp4"
    hs, boxes = make_broadcast(clip, path)
    return clip, path, hs, boxes


def test_reader_window_and_info(broadcast):
    _, path, _, _ = broadcast
    with VideoReader(path, 0.3, 1.2) as r:
        assert (r.info.fps, r.info.n_frames, r.info.width, r.info.height) == (
            10,
            9,
            960,
            540,
        )
        frames = list(r)
        assert [i for i, _ in frames] == list(range(9))
        assert frames[0][1].shape == (540, 960, 3)


def test_read_random_access(broadcast):
    _, path, _, _ = broadcast
    with VideoReader(path) as r:
        a = r.read(7)
        r.read(2)
        np.testing.assert_array_equal(a, r.read(7))
        with pytest.raises(IndexError):
            r.read(20)


def test_synthetic_broadcast_boxes_match_homography(broadcast):
    clip, _, hs, boxes = broadcast
    merged = boxes.merge(clip.frames, on=["frame", "track_id"], suffixes=("_box", ""))
    for f, g in merged.groupby("frame"):
        feet = np.column_stack(((g.x1 + g.x2) / 2, g.y2))
        np.testing.assert_allclose(project(hs[f], feet), g[["x", "y"]], atol=0.001)
