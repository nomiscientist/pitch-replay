import json
import numpy as np
import pandas as pd
import pytest
from pitch_replay.tracking import Clip, TrackingFormatError, load_clip, save_clip
from pitch_replay import stats
from test_tracking import meta, rows
from test_stats import point

RECT = [-52.5, -34, 52.5, -34, 52.5, 34, -52.5, 34]


def test_view_round_trip_and_missing_frame(tmp_path):
    m = meta()
    m.home_attacks = "left"
    c = Clip(m, rows(), view=pd.DataFrame({"frame": [0], "polygon": [RECT]}))
    save_clip(c, tmp_path)
    loaded = load_clip(tmp_path)
    assert loaded.meta.home_attacks == "left"
    assert str(loaded.view.frame.dtype) == "int32"
    np.testing.assert_allclose(loaded.visible_polygon(0), np.array(RECT).reshape(-1, 2))
    assert loaded.visible_polygon(1) is None
    # Saving a full-pitch clip over an old extraction must remove stale view data.
    save_clip(Clip(meta(), rows()), tmp_path)
    assert not (tmp_path / "view.parquet").exists()


def test_old_folder_full_pitch(tmp_path):
    save_clip(Clip(meta(), rows()), tmp_path)
    path = tmp_path / "match.json"
    data = json.loads(path.read_text())
    data.pop("home_attacks", None)
    path.write_text(json.dumps(data))
    c = load_clip(tmp_path)
    assert c.view is None and c.meta.home_attacks is None
    np.testing.assert_allclose(c.visible_polygon(0), np.array(RECT).reshape(-1, 2))


@pytest.mark.parametrize(
    "polygon",
    [
        [0, 0, 1, 0],
        [0, 0, 1, 0, 1, 1, 0],
        [0, 0, 1, 0, np.nan, 1],
        [0, 0, 60, 0, 0, 1],
        [0, 0, 2, 0, 1, 0.2, 2, 2, 0, 2],
        [0, 0, 1, 1, 2, 2],
        [0, 0, 2, 2, 0, 2, 2, 0],
        list(range(18)),
    ],
)
def test_invalid_view_polygon(polygon):
    with pytest.raises(TrackingFormatError, match="view|polygon"):
        Clip(meta(), rows(), view=pd.DataFrame({"frame": [0], "polygon": [polygon]}))


@pytest.mark.parametrize("frames", [[-1], [10], [0.5], [0, 0], [2**32]])
def test_invalid_view_frames(frames):
    with pytest.raises(TrackingFormatError, match="view|frame"):
        Clip(
            meta(),
            rows(),
            view=pd.DataFrame({"frame": frames, "polygon": [RECT] * len(frames)}),
        )


def test_invalid_direction():
    m = meta()
    m.home_attacks = "up"
    with pytest.raises(TrackingFormatError, match="home_attacks"):
        Clip(m, rows())


def test_attack_directions_observed_usable_and_explicit():
    data = [
        point(0, x + offset, i, i + 1 + j * 10, role)
        for j, (role, offset) in enumerate([("home", -10), ("away", 10)])
        for i, x in enumerate([-2, -1, 1, 2])
    ]
    c = Clip(meta(), rows(data))
    assert stats.attack_directions(c) == {"home": 1, "away": -1}
    from pitch_replay.tracking import Segment

    m = meta()
    m.segments = [Segment(0, 0, False)]
    assert stats.attack_directions(Clip(m, rows(data))) is None
    c.meta.home_attacks = "left"
    assert stats.attack_directions(c) == {"home": -1, "away": 1}
    interleaved = rows(data)
    interleaved.loc[interleaved.role == "away", "x"] -= 20
    assert stats.attack_directions(Clip(meta(), interleaved)) is None
    interleaved.loc[interleaved.role == "away", "observed"] = False
    assert stats.attack_directions(Clip(meta(), interleaved)) is None


@pytest.mark.parametrize(
    "orientation,expected",
    [("HOME_AWAY", "right"), ("AWAY_HOME", "left"), ("NOT_SET", None)],
)
def test_importer_orientation(orientation, expected):
    from test_importers import tiny_dataset
    from pitch_replay.importers import clip_from_kloppy
    from kloppy.domain import Orientation

    dataset = tiny_dataset()
    dataset.metadata.orientation = getattr(Orientation, orientation)
    assert clip_from_kloppy(dataset).meta.home_attacks == expected


def test_importer_period_two_reverses_direction():
    from test_importers import tiny_dataset
    from pitch_replay.importers import clip_from_kloppy

    dataset = tiny_dataset()
    dataset.records[0].period.id = 2
    assert clip_from_kloppy(dataset).meta.home_attacks == "left"
