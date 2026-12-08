import numpy as np
import pandas as pd
from pitch_replay.extract.ball import select_ball
from pitch_replay.extract.detect import DET_COLUMNS
from pitch_replay.extract.calibration import FrameMapping


def dets(points):
    return pd.DataFrame(
        [(f, x - 0.1, y - 0.1, x + 0.1, y + 0.1, c, "ball") for f, x, y, c in points],
        columns=DET_COLUMNS,
    )


def maps(n):
    return [FrameMapping(np.eye(3), 0, True, 0) for _ in range(n)]


def test_ball_prefers_consistent_path_over_bright_static_false_positive():
    d = dets(
        [(f, 10 + 0.4 * f, 5, 0.6) for f in range(100) if f % 5 in (0, 2)]
        + [(f, -41.5, 0, 0.25) for f in range(100)]
    )
    out = select_ball(d, maps(100), 25)
    assert len(out) > 80 and np.hypot(out.x + 41.5, out.y).min() > 1.5
    assert out.y.eq(5).all()


def test_ball_short_gap_bridged_with_half_confidence():
    out = select_ball(dets([(0, 0, 0, 0.8), (3, 3, 0, 0.8)]), maps(4), 10)
    assert out.frame.tolist() == [0, 1, 2, 3]
    assert out.observed.all() and out.confidence.tolist() == [0.8, 0.5, 0.5, 0.8]
    np.testing.assert_allclose(out.x, [0, 1, 2, 3])


def test_ball_long_gap_left_empty():
    out = select_ball(dets([(0, 0, 5, 0.8), (8, 1, 5, 0.8)]), maps(9), 10)
    assert out.frame.tolist() == [0, 8]


def test_no_candidates_gives_empty_frame():
    out = select_ball(pd.DataFrame(columns=DET_COLUMNS), maps(3), 25)
    assert out.empty and list(out) == ["frame", "x", "y", "observed", "confidence"]


def test_ball_never_bridges_unusable_or_cut():
    m = maps(4)
    m[1] = FrameMapping(None, 9, False)
    m[2].segment_id = 1
    m[3].segment_id = 1
    out = select_ball(dets([(0, 0, 5, 0.8), (3, 1, 5, 0.8)]), m, 10)
    assert out.frame.tolist() == [0, 3]


def test_ball_off_pitch_candidates_dropped():
    assert select_ball(dets([(0, 0, 37, 0.9)]), maps(1), 25).empty


def test_ball_respects_custom_pitch_dimensions():
    d = dets([(0, 57, 0, 0.9)])
    d.attrs.update(pitch_length=120.0, pitch_width=80.0)
    assert len(select_ball(d, maps(1), 25)) == 1
    d = dets([(0, 0, 33, 0.9)])
    d.attrs.update(pitch_length=90.0, pitch_width=60.0)
    assert select_ball(d, maps(1), 25).empty


def test_moving_ball_can_cross_penalty_spot():
    out = select_ball(
        dets([(f, -43 + f * 0.4, 0, 0.8) for f in range(10)]), maps(10), 25
    )
    assert len(out) == 10


def test_long_stationary_false_path_is_penalised_away_from_spots():
    d = dets(
        [(f, 10 + 0.4 * f, 5, 0.6) for f in range(100) if f % 5 in (0, 2)]
        + [(f, -20, 10, 0.25) for f in range(100)]
    )
    out = select_ball(d, maps(100), 25)
    assert out.y.eq(5).all()


def test_stationary_run_with_mapping_jitter_cannot_beat_sparse_moving_ball():
    d = dets(
        [(f, 10 + 0.4 * f, 5, 0.6) for f in range(100) if f % 5 in (0, 2)]
        + [(f, -20 + 0.15 * (-1) ** f, 10, 0.25) for f in range(100)]
    )
    out = select_ball(d, maps(100), 25)
    assert out.y.eq(5).all()
