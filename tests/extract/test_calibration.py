import numpy as np
import pytest
from pitch_replay.extract.calibration import (
    Calibration,
    Keyframe,
    KeyframeFlowMapper,
    save_calibration,
    load_calibration,
)
from pitch_replay.extract.homography import CalibrationError, project, unproject
from pitch_replay.extract.pitch_model import LANDMARKS
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Segment
from synthetic_broadcast import make_broadcast

NAMES = [
    "left_corner_far",
    "right_corner_far",
    "left_corner_near",
    "right_corner_near",
    "centre_spot",
    "centre_circle_top",
    "left_penalty_spot",
    "right_penalty_spot",
]


def calibration(hs, fps, frames):
    return Calibration(
        "synthetic",
        fps,
        105,
        68,
        [
            Keyframe(
                f,
                dict(
                    zip(
                        NAMES,
                        map(tuple, unproject(hs[f], [LANDMARKS[n] for n in NAMES])),
                    )
                ),
            )
            for f in frames
        ],
    )


@pytest.fixture
def pan(tmp_path):
    clip = synthetic_clip(6.1, fps=10)
    path = tmp_path / "pan.mp4"
    hs, boxes = make_broadcast(clip, path)
    return path, hs, boxes


def test_calibration_round_trip(tmp_path):
    c = calibration([np.eye(3)], 10, [0])
    p = tmp_path / "cal.json"
    save_calibration(c, p)
    assert load_calibration(p) == c


def test_keyframe_with_three_points_raises_naming_frame():
    c = Calibration(
        "x", 10, 105, 68, [Keyframe(17, {n: LANDMARKS[n] for n in NAMES[:3]})]
    )
    with pytest.raises(CalibrationError, match="17"):
        KeyframeFlowMapper(c)


def test_unknown_landmark_name_raises():
    c = calibration([np.eye(3)], 10, [0])
    c.keyframes[0].points["typo"] = (1, 2)
    with pytest.raises(CalibrationError, match="0.*typo"):
        KeyframeFlowMapper(c)


def test_collinear_keyframe_names_frame():
    c = Calibration(
        "x",
        10,
        105,
        68,
        [Keyframe(23, dict(zip(NAMES[:4], [(i, i) for i in range(4)])))],
    )
    with pytest.raises(CalibrationError, match="23.*collinear"):
        KeyframeFlowMapper(c)


def test_flow_mapper_tracks_synthetic_pan(pan):
    path, hs, _ = pan
    with VideoReader(path) as r:
        maps = KeyframeFlowMapper(calibration(hs, 10, [0, 30, 60])).map_frames(
            r, [Segment(0, 60, True)]
        )
    assert sum(m.usable for m in maps) >= 0.95 * 61
    grid = np.array([[-40, -25], [0, 0], [40, 25]])
    for h, m in zip(hs, maps):
        if m.usable:
            assert (
                np.max(np.linalg.norm(project(m.H, unproject(h, grid)) - grid, axis=1))
                < 1
            )


def test_single_keyframe_extrapolates_then_unusable(pan):
    path, hs, _ = pan
    with VideoReader(path) as r:
        m = KeyframeFlowMapper(calibration(hs, 10, [0])).map_frames(
            r, [Segment(0, 60, True)]
        )
    assert m[30].usable and not m[31].usable


def test_gap_longer_than_max_is_unusable(pan):
    path, hs, _ = pan
    with VideoReader(path) as r:
        m = KeyframeFlowMapper(calibration(hs, 10, [0, 60]), max_gap_s=4).map_frames(
            r, [Segment(0, 60, True)]
        )
    assert m[0].usable and m[60].usable and not m[30].usable


def test_unusable_segment_has_no_mapping(pan):
    path, hs, _ = pan
    with VideoReader(path) as r:
        m = KeyframeFlowMapper(calibration(hs, 10, [0, 60])).map_frames(
            r, [Segment(0, 60, False)]
        )
    assert all(not a.usable and a.H is None for a in m)


def test_segment_without_keyframe_is_unusable(pan):
    path, hs, _ = pan
    with VideoReader(path) as r:
        m = KeyframeFlowMapper(calibration(hs, 10, [0])).map_frames(
            r, [Segment(0, 9, True), Segment(10, 20, False), Segment(21, 60, True)]
        )
    assert not any(a.usable for a in m[21:])


def test_flow_mapper_on_partial_pitch_broadcast(tmp_path):
    path = tmp_path / "partial.mp4"
    hs, boxes = make_broadcast(synthetic_clip(3.1, 10), path, partial_pitch=True)
    keys = []
    for frame in [0, 15, 30]:
        points = {
            n: tuple(unproject(hs[frame], [world])[0]) for n, world in LANDMARKS.items()
        }
        visible = {n: p for n, p in points.items() if 0 < p[0] < 960 and 0 < p[1] < 540}
        keys.append(Keyframe(frame, visible))
    assert len(keys[0].points) < len(LANDMARKS) and not boxes.empty
    c = Calibration("partial", 10, 105, 68, keys)
    with VideoReader(path) as reader:
        mappings = KeyframeFlowMapper(c).map_frames(reader, [Segment(0, 30, True)])
    assert sum(m.usable for m in mappings) >= 0.95 * 31
    xs, ys = np.meshgrid(np.linspace(0, 959, 12), np.linspace(0, 539, 9))
    pixels = np.column_stack((xs.ravel(), ys.ravel()))
    for h, m in zip(hs, mappings):
        true = project(h, pixels)
        inside = (np.abs(true[:, 0]) < 52.5) & (np.abs(true[:, 1]) < 34)
        if m.usable:
            assert (
                np.median(
                    np.linalg.norm(project(m.H, pixels[inside]) - true[inside], axis=1)
                )
                < 1
            )
