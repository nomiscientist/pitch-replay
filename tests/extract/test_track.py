import numpy as np
import pandas as pd
from pitch_replay.extract.detect import FakeDetector, DET_COLUMNS
from pitch_replay.extract.track import track_people
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Segment
from synthetic_broadcast import make_broadcast


def test_tracking_keeps_ids_on_synthetic(tmp_path):
    _, b = make_broadcast(synthetic_clip(6, 10), tmp_path / "fake.mp4")
    b.loc[:, ["x1", "y1", "x2", "y2"]] += np.random.default_rng(1).normal(
        0, 2, (len(b), 4)
    )
    det = FakeDetector(b).detect((f, None) for f in range(60))
    out = track_people(det, 10, [Segment(0, 59, True)])
    assert out.track_id.nunique() <= 30
    assert len(out) > 23 * 60 * 0.85
    assert out.track_id.dtype.kind in "iu" and not out.cls.eq("ball").any()


def test_tracks_do_not_cross_segments():
    det = pd.DataFrame(
        [(f, 10, 10, 25, 50, 0.95, "person") for f in range(10)], columns=DET_COLUMNS
    )
    out = track_people(
        det, 10, [Segment(0, 3, True), Segment(4, 5, False), Segment(6, 9, True)]
    )
    assert set(out.loc[out.frame < 4, "track_id"]).isdisjoint(
        out.loc[out.frame > 5, "track_id"]
    )
    assert not out.frame.isin([4, 5]).any()


def test_empty_detections_give_empty_tracks():
    out = track_people(pd.DataFrame(columns=DET_COLUMNS), 25, [Segment(0, 10, True)])
    assert out.empty and list(out) == DET_COLUMNS + ["track_id"]


def test_empty_frame_does_not_reset_tracker():
    det = pd.DataFrame(
        [(f, 10, 10, 25, 50, 0.95, "person") for f in [0, 1, 3, 4]], columns=DET_COLUMNS
    )
    assert track_people(det, 10, [Segment(0, 4, True)]).track_id.nunique() == 1
