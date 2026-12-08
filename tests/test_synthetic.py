import numpy as np
import pandas as pd

from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import validate_frames


def test_synthetic_is_valid_and_deterministic():
    a, b = synthetic_clip(), synthetic_clip()
    pd.testing.assert_frame_equal(a.frames, b.frames)
    pd.testing.assert_frame_equal(a.frames, validate_frames(a.frames, a.meta))
    assert a.meta.n_frames == 250
    assert a.at(0).role.value_counts().to_dict() == {
        "home": 11,
        "away": 11,
        "referee": 1,
        "ball": 1,
    }
    for _, frame in a.frames.groupby("frame"):
        ball = frame[frame.role == "ball"][["x", "y"]].to_numpy()[0]
        players = frame[frame.role.isin(["home", "away"])][["x", "y"]].to_numpy()
        assert np.linalg.norm(players - ball, axis=1).min() <= 1


def test_synthetic_has_unobserved_rows():
    clip = synthetic_clip()
    assert clip.frames.loc[~clip.frames.observed, "track_id"].nunique() >= 2


def test_synthetic_speeds_plausible():
    clip = synthetic_clip()
    for _, rows in clip.frames[clip.frames.role != "ball"].groupby("track_id"):
        assert (
            np.linalg.norm(np.diff(rows[["x", "y"]], axis=0), axis=1).max()
            * clip.meta.fps
            <= 9
        )


def test_offline_demo_has_possession_and_passes_for_both_teams():
    from pitch_replay.stats import possession, summary

    clip = synthetic_clip()
    owners = possession(clip)
    totals = summary(clip)
    for role in ("home", "away"):
        assert 0.1 < totals["possession_share"][role] < 0.9
        assert totals["pass_count"][role] >= 2
        assert owners.loc[owners.owner_role == role, "owner_track_id"].nunique() >= 3
