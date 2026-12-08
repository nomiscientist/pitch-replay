from pathlib import Path

import json

import pandas as pd
import pytest

from pitch_replay.tracking import (
    Clip,
    FRAME_COLUMNS,
    MatchMeta,
    Segment,
    TeamMeta,
    TrackingFormatError,
    load_clip,
    save_clip,
    validate_frames,
)


def meta(n_frames=10, segments=None):
    return MatchMeta(
        25.0,
        TeamMeta("Home", "#E63946"),
        TeamMeta("Away", "#2A6FDB"),
        "test",
        n_frames,
        segments or [],
    )


def rows(data=None):
    return pd.DataFrame(
        data
        if data is not None
        else [
            (1, 0.04, 2, "away", 1, 2, True, 1),
            (0, 0, 1, "home", 0, 0, True, 1),
        ],
        columns=FRAME_COLUMNS,
    )


def test_round_trip(tmp_path):
    clip = Clip(meta(), rows())
    save_clip(clip, tmp_path)
    loaded = load_clip(tmp_path)
    assert loaded.meta == clip.meta
    pd.testing.assert_frame_equal(loaded.frames, clip.frames)
    assert clip.duration == 0.4


def test_empty_clip_round_trip(tmp_path):
    clip = Clip(meta(), rows([]))
    save_clip(clip, tmp_path)
    loaded = load_clip(tmp_path)
    pd.testing.assert_frame_equal(loaded.frames, clip.frames)
    assert loaded.at(3).empty


def test_missing_column():
    with pytest.raises(TrackingFormatError):
        validate_frames(rows().drop(columns="t"), meta())


def test_invalid_role():
    df = rows()
    df.loc[0, "role"] = "invalid"
    with pytest.raises(TrackingFormatError):
        validate_frames(df, meta())


@pytest.mark.parametrize("column", ["x", "y"])
def test_nan_coordinates(column):
    df = rows()
    df[column] = float("nan")
    with pytest.raises(TrackingFormatError):
        validate_frames(df, meta())


def test_duplicate_frame_track():
    with pytest.raises(TrackingFormatError):
        validate_frames(pd.concat([rows(), rows()]), meta())


@pytest.mark.parametrize("frame", [-1, 10])
def test_frame_out_of_range(frame):
    df = rows()
    df.loc[0, "frame"] = frame
    with pytest.raises(TrackingFormatError):
        validate_frames(df, meta())


def test_unsupported_version_on_load(tmp_path):
    save_clip(Clip(meta(), rows()), tmp_path)
    path = tmp_path / "match.json"
    data = json.loads(path.read_text())
    data["format_version"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(TrackingFormatError, match="version"):
        load_clip(tmp_path)


def test_usable_default_true_with_no_segments():
    assert Clip(meta(), rows()).usable(3)


def test_usable_false_inside_unusable_segment():
    clip = Clip(meta(segments=[Segment(2, 4, False)]), rows())
    assert not clip.usable(2)
    assert not clip.usable(4)
    assert clip.usable(5)


def test_at_returns_only_that_frame():
    clip = Clip(meta(), rows())
    assert clip.at(0).track_id.tolist() == [1]
    assert clip.at(1).track_id.tolist() == [2]
    assert clip.at(9).empty
    assert list(clip.frames.dtypes.astype(str)) == list(FRAME_COLUMNS.values())


@pytest.mark.parametrize("value", ["False", "True", float("nan"), None, 2])
def test_observed_rejects_ambiguous_values(value):
    df = rows().astype({"observed": "object"})
    df.loc[0, "observed"] = value
    with pytest.raises(TrackingFormatError, match="observed"):
        validate_frames(df, meta())


@pytest.mark.parametrize("column", ["frame", "track_id"])
@pytest.mark.parametrize("value", [0.9, 2**32, -(2**31) - 1, float("nan")])
def test_identifiers_reject_fractional_null_and_overflow(column, value):
    df = rows().astype({column: "object"})
    df.loc[0, column] = value
    with pytest.raises(TrackingFormatError, match=column):
        validate_frames(df, meta())


@pytest.mark.parametrize("column", ["frame", "track_id"])
def test_int64_overflow_must_not_wrap_to_zero(column):
    df = rows()
    df[column] = pd.Series([2**32, 1], dtype="int64")
    with pytest.raises(TrackingFormatError):
        validate_frames(df, meta())


@pytest.mark.parametrize(
    "segment",
    [
        Segment(-1, 2, False),
        Segment(4, 3, True),
        Segment(0, 10, False),
        Segment(10, 10, True),
    ],
)
def test_invalid_segment_bounds_rejected(segment):
    with pytest.raises(TrackingFormatError, match="segment"):
        Clip(meta(segments=[segment]), rows([]))


def test_zero_frame_clip_rejects_segments():
    with pytest.raises(TrackingFormatError, match="segment"):
        Clip(meta(0, [Segment(0, 0, True)]), rows([]))


@pytest.mark.parametrize("role", ["home", "away"])
@pytest.mark.parametrize(
    "colour", ["red", "#fff", "#GG0000", "123456", "#123456\n", None]
)
def test_invalid_team_colour_rejected(role, colour):
    m = meta()
    setattr(m, role, TeamMeta(role.title(), colour))
    with pytest.raises(TrackingFormatError, match="colour"):
        Clip(m, rows([]))


def test_clip_equality_uses_identity():
    a, b = Clip(meta(), rows()), Clip(meta(), rows())
    assert a == a
    assert not (a == b)


def test_cache_dir_override_and_default_are_independent_of_cwd(tmp_path, monkeypatch):
    from pitch_replay import tracking

    monkeypatch.delenv("PITCH_REPLAY_CACHE", raising=False)
    before = tracking.cache_dir()
    monkeypatch.chdir(tmp_path)
    assert tracking.cache_dir() == before
    assert before.is_absolute() and before.is_relative_to(Path.home())
    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path / "chosen"))
    assert tracking.cache_dir() == tmp_path / "chosen"


@pytest.mark.parametrize(
    "start,end,expected",
    [(0, None, (0, 10)), (0.041, 0.121, (2, 4)), (0, 20, (0, 10)), (5, None, (10, 10))],
)
def test_shared_frame_range(start, end, expected):
    from pitch_replay import tracking

    assert tracking.frame_range(10, 25, start, end) == expected


def test_shared_default_team_colours(monkeypatch):
    from pitch_replay import tracking
    from pitch_replay.synthetic import synthetic_clip
    from pitch_replay.importers import clip_from_kloppy
    from test_importers import tiny_dataset

    monkeypatch.setitem(tracking.DEFAULT_TEAM_COLOURS, "home", "#112233")
    monkeypatch.setitem(tracking.DEFAULT_TEAM_COLOURS, "away", "#445566")
    for c in (synthetic_clip(0.1), clip_from_kloppy(tiny_dataset())):
        for role in ("home", "away"):
            assert getattr(c.meta, role).colour == tracking.DEFAULT_TEAM_COLOURS[role]
