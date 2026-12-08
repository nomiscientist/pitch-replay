"""Regressions from the independently reproduced extractor review (items 1–4)."""

from pathlib import Path

import numpy as np
import pytest
from pitch_replay.extract.homography import (
    fit_homography,
    project,
    unproject,
    CalibrationError,
)
from pitch_replay.extract.calibration import Calibration, Keyframe, KeyframeFlowMapper
from pitch_replay.extract.pitch_model import LANDMARKS as L
from pitch_replay.tracking import Segment
from pitch_replay.extract.video import VideoInfo

CAM = np.array([[16.0, 2.0, 960.0], [0.0, 9.0, 560.0], [0.0, 0.004, 1.0]])
H = np.linalg.inv(CAM)
NAMES = [
    "left_penalty_area_top_left",
    "left_penalty_area_top_right",
    "left_penalty_area_bottom_right",
    "left_penalty_area_bottom_left",
    "left_penalty_spot",
    "left_goal_area_top_right",
]


def test_three_collinear_of_four_rejected():
    p = np.array(
        [
            L[n]
            for n in [
                "centre_spot",
                "halfway_far",
                "halfway_near",
                "centre_circle_left",
            ]
        ]
    )
    with pytest.raises(CalibrationError, match="collinear|condition|degenerate"):
        fit_homography(unproject(H, p), p)


def test_reflected_fit_rejected():
    p = np.array([L[n] for n in NAMES])
    px = unproject(H, p * np.array([1, -1]))
    with pytest.raises(CalibrationError, match="reflect"):
        fit_homography(px, p)


def test_nearly_degenerate_fit_rejected():
    p = np.array([[0, 0], [1, 0], [2, 1e-8], [0, 1.0]])
    with pytest.raises(CalibrationError, match="collinear|condition|degenerate"):
        fit_homography(unproject(H, p), p)


def test_noisy_six_clicks_cannot_claim_zero_error():
    p = np.array([L[n] for n in NAMES])
    px = unproject(H, p) + np.random.default_rng(0).normal(0, 25, (6, 2))
    with pytest.raises(CalibrationError, match="inlier"):
        fit_homography(px, p)


def test_residual_includes_held_out_bad_click():
    p = np.array([L[n] for n in NAMES])
    px = unproject(H, p)
    px[-1] += [20, 10]
    fit = fit_homography(px, p)
    assert fit.n_inliers == 5 and fit.residual_m > 0.5


def test_four_click_error_is_unknown():
    p = np.array([L[n] for n in NAMES[:4]])
    assert np.isnan(fit_homography(unproject(H, p), p).residual_m)


def test_anchor_residual_is_gated():
    p = np.array([L[n] for n in NAMES])
    px = unproject(H, p)
    px[-1] += [20, 10]
    c = Calibration("x", 10, 105, 68, [Keyframe(17, dict(zip(NAMES, map(tuple, px))))])
    with pytest.raises(CalibrationError, match="17.*error"):
        KeyframeFlowMapper(c, max_error_m=0.1)


class Reader:
    info = VideoInfo(Path("x.mp4"), 10, 21, 1920, 1080)

    def read(self, f):
        return np.zeros((1080, 1920, 3), np.uint8)


def anchors():
    p = np.array([L[n] for n in NAMES])
    return Calibration(
        "x",
        10,
        105,
        68,
        [
            Keyframe(f, dict(zip(NAMES, map(tuple, unproject(H, p + [dx, 0])))))
            for f, dx in [(0, 0), (20, 4)]
        ],
    )


def test_uncertainty_varies_with_distance_from_anchor(monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.extract.calibration.camera_motion", lambda *a: np.eye(3)
    )
    maps = KeyframeFlowMapper(anchors(), max_error_m=10).map_frames(
        Reader(), [Segment(0, 20, True)]
    )
    assert maps[1].error_m < maps[5].error_m < maps[10].error_m
    assert maps[10].error_m == pytest.approx(4, abs=0.01)
    assert maps[1].error_m == pytest.approx(4 * 4 * 0.05 * 0.95, abs=0.01)


def test_one_sided_error_is_unknown(monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.extract.calibration.camera_motion", lambda *a: np.eye(3)
    )
    c = anchors()
    c.keyframes = c.keyframes[:1]
    maps = KeyframeFlowMapper(c).map_frames(Reader(), [Segment(0, 20, True)])
    assert maps[1].usable and np.isnan(maps[1].error_m)


def test_near_anchor_survives_bad_opposite_chain(monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.extract.calibration.camera_motion", lambda *a: np.eye(3)
    )
    maps = KeyframeFlowMapper(anchors(), max_error_m=0.5).map_frames(
        Reader(), [Segment(0, 20, True)]
    )
    assert maps[1].usable and np.isnan(maps[1].error_m)
    assert not maps[10].usable


def test_unconfirmed_points_roundtrip_and_refusal(tmp_path, monkeypatch):
    from pitch_replay.extract.calibrate_ui import CalibrationSession, preplace
    from pitch_replay.extract.calibration import load_calibration, save_calibration

    s = CalibrationSession(Reader.info, every_s=2)
    s.calibration.keyframes[0].points = anchors().keyframes[0].points
    monkeypatch.setattr(
        "pitch_replay.extract.calibrate_ui.camera_motion", lambda *a: np.eye(3)
    )
    s.next_keyframe()
    preplace(s, Reader(), 0)
    path = tmp_path / "cal.json"
    save_calibration(s.to_calibration(), path)
    c = load_calibration(path)
    assert c.keyframes[1].confirmed == []
    assert s.status()[20]["state"] == "pre-placed"
    with pytest.raises(CalibrationError, match="20.*confirmed"):
        KeyframeFlowMapper(c)
    s.select_landmark(NAMES[0])
    s.place(*s.calibration.keyframes[1].points[NAMES[0]])
    assert s.calibration.keyframes[1].confirmed == [NAMES[0]]
    s.accept_keyframe()
    KeyframeFlowMapper(s.to_calibration())


def test_valid_camera_horizon_above_visible_pitch():
    # Homogeneous sign is arbitrary: H[2,2] need not be positive when the
    # broadcast horizon is inside the image but above all pitch landmarks.
    camera_h = np.array([[0.1, 0, 0], [0, 0.1, -20], [0, 0.001, -0.1]])
    pixels = np.array(
        [[100, 300], [500, 300], [100, 600], [500, 600], [300, 400], [300, 500]]
    )
    world = project(camera_h, pixels)
    fit = fit_homography(pixels, world)
    np.testing.assert_allclose(project(fit.H, pixels), world, atol=1e-4)


def test_unknown_anchor_error_does_not_disable_closure_gate(monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.extract.calibration.camera_motion", lambda *a: np.eye(3)
    )
    c = anchors()
    for k in c.keyframes:
        k.points = {n: k.points[n] for n in NAMES[:4]}
    maps = KeyframeFlowMapper(c, max_error_m=0.5).map_frames(
        Reader(), [Segment(0, 20, True)]
    )
    assert not maps[10].usable
