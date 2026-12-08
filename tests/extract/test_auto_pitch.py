import builtins
from types import SimpleNamespace
import numpy as np
import pytest
from pitch_replay.extract.auto_pitch import KeypointModelMapper, DEFAULT_KEYPOINT_NAMES
from pitch_replay.extract import ExtractNotInstalled
from pitch_replay.extract.pitch_model import LANDMARKS
from pitch_replay.extract.video import VideoReader
from pitch_replay.tracking import Segment
from synthetic_broadcast import make_broadcast
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.extract.homography import project, unproject


def test_auto_pitch_missing_ultralytics_message(monkeypatch):
    original = builtins.__import__

    def blocked(name, *a, **kw):
        if name == "ultralytics":
            raise ImportError("missing")
        return original(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(
        ExtractNotInstalled, match="AGPL-3.0.*not installed.*pip install ultralytics"
    ):
        KeypointModelMapper("x")


def test_auto_pitch_fit_from_fake_keypoints(tmp_path, monkeypatch):
    path = tmp_path / "x.mp4"
    hs, _ = make_broadcast(synthetic_clip(0.3, 10), path, pan=False)
    names = DEFAULT_KEYPOINT_NAMES
    xy = unproject(hs[0], [LANDMARKS[n] for n in names])

    class Fake:
        def predict(self, *a, **kw):
            return [
                SimpleNamespace(
                    keypoints=SimpleNamespace(
                        xy=np.array([xy]), conf=np.ones((1, len(xy)))
                    )
                )
            ]

    monkeypatch.setattr(
        "pitch_replay.extract.auto_pitch.import_ultralytics", lambda: lambda _: Fake()
    )
    mapper = KeypointModelMapper("x", device="cpu")
    with VideoReader(path) as r:
        maps = mapper.map_frames(r, [Segment(0, 2, True)])
    assert all(m.usable for m in maps)
    np.testing.assert_allclose(
        project(maps[1].H, xy), [LANDMARKS[n] for n in names], atol=0.001
    )


def test_auto_pitch_smoothing_uses_original_symmetric_samples(tmp_path, monkeypatch):
    path = tmp_path / "static.mp4"
    hs, _ = make_broadcast(synthetic_clip(0.5, 10), path, pan=False)
    pixels = unproject(hs[0], [LANDMARKS[n] for n in DEFAULT_KEYPOINT_NAMES])
    shifts = [0.0, 0.0, 30.0, 0.0, 0.0]

    class Fake:
        def predict(self, *a, **kw):
            xy = pixels + np.array([shifts.pop(0), 0.0])
            return [
                SimpleNamespace(
                    keypoints=SimpleNamespace(
                        xy=np.array([xy]), conf=np.ones((1, len(xy)))
                    )
                )
            ]

    monkeypatch.setattr(
        "pitch_replay.extract.auto_pitch.import_ultralytics", lambda: lambda _: Fake()
    )
    mapper = KeypointModelMapper("x", device="cpu", smooth_s=0.2)
    with VideoReader(path) as r:
        maps = mapper.map_frames(r, [Segment(0, 4, True)])
    before = unproject(maps[1].H, [[0, 0]])
    after = unproject(maps[3].H, [[0, 0]])
    np.testing.assert_allclose(before, after, atol=1e-4)
