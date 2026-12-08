import builtins
import numpy as np
import pandas as pd
import pytest
from pitch_replay.extract.detect import (
    DET_COLUMNS,
    FakeDetector,
    RFDetrDetector,
    UltralyticsDetector,
)
from pitch_replay.extract import ExtractNotInstalled


def test_fake_detector_columns():
    boxes = pd.DataFrame(
        [(0, 1, "home", 1, 2, 3, 4), (0, 24, "ball", 1, 2, 3, 4)],
        columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2"],
    )
    out = FakeDetector(boxes).detect([(0, np.zeros((10, 10, 3), np.uint8))])
    assert list(out) == DET_COLUMNS and out.cls.tolist() == ["person", "ball"]
    assert len(FakeDetector(boxes, drop_ball_every=1).detect([(0, None)])) == 1


def test_rfdetr_rejects_non_apache_size():
    with pytest.raises(ValueError, match="nano.*small.*medium.*large"):
        RFDetrDetector("xlarge")


def test_ultralytics_missing_message(monkeypatch):
    original = builtins.__import__

    def blocked(name, *args, **kw):
        if name == "ultralytics":
            raise ImportError("missing")
        return original(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(
        ExtractNotInstalled, match="AGPL-3.0.*not installed.*pip install ultralytics"
    ):
        UltralyticsDetector("x")


def test_rfdetr_rgb_thresholds_and_batches(monkeypatch):
    import supervision as sv

    detector = RFDetrDetector(device="cpu", batch=2)

    class Model:
        def predict(self, images, threshold):
            assert all(im[0, 0].tolist() == [3, 2, 1] for im in images)
            return [
                sv.Detections(
                    xyxy=np.array([[1, 1, 4, 5]] * 4, float),
                    confidence=np.array([0.4, 0.2, 0.1, 0.9]),
                    class_id=np.array([1, 37, 37, 3]),
                )
                for _ in images
            ]

    detector._model = Model()
    out = detector.detect(
        (i, np.full((8, 8, 3), [1, 2, 3], np.uint8)) for i in range(3)
    )
    assert out.groupby("frame").size().tolist() == [2, 2, 2]
    assert out.cls.tolist() == ["person", "ball"] * 3


@pytest.mark.models
def test_rfdetr_runs_on_a_frame():
    out = RFDetrDetector(device="cpu").detect(
        [(0, np.full((540, 960, 3), (40, 120, 40), np.uint8))]
    )
    assert list(out) == DET_COLUMNS
    assert out.cls.isin(["person", "ball", "referee", "goalkeeper"]).all()
