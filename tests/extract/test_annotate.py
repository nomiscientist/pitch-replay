import numpy as np
import pandas as pd
from pitch_replay.extract.annotate import annotate_frame


def test_annotate_draws_in_team_colour():
    image = np.zeros((100, 140, 3), np.uint8)
    boxes = pd.DataFrame(
        [(0, 1, 30, 20, 50, 70), (0, 0, 80, 30, 85, 35)],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    )
    rgb = annotate_frame(
        image,
        boxes,
        {1: "home", 0: "ball"},
        {"home": "#E63946", "ball": "#FFFFFF"},
        labels=False,
    )
    from pitch_replay.colours import display_colours

    colour = display_colours({"home": "#E63946"})["home"]
    expected = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)])
    assert (np.linalg.norm(rgb.astype(float) - expected, axis=2) < 30).sum() > 10
    assert rgb[:30, 70:95].sum() > 0
    assert not image.any()


def test_annotate_handles_no_boxes():
    im = np.full((20, 30, 3), [1, 2, 3], np.uint8)
    out = annotate_frame(
        im, pd.DataFrame(columns=["track_id", "x1", "y1", "x2", "y2"]), {}, {}
    )
    assert out[0, 0].tolist() == [3, 2, 1]


def test_string_label_modes_and_smoothed_speed():
    import pandas as pd
    import numpy as np
    from pitch_replay.extract.annotate import annotate_frame

    image = np.zeros((360, 640, 3), dtype=np.uint8)
    boxes = pd.DataFrame(
        [[0, 99, 100, 100, 120, 160]],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    )
    args = (image, boxes, {99: "home"}, {"home": "#E63946", "away": "#2A6FDB"})
    off = annotate_frame(*args, labels="off")
    np.testing.assert_array_equal(off, annotate_frame(*args, labels=False))
    ids = annotate_frame(*args, labels="id")
    np.testing.assert_array_equal(ids, annotate_frame(*args, labels=True))
    assert np.any(ids != off)
    speed = annotate_frame(*args, labels="speed", speeds={99: 8.0})
    assert np.any(speed != off) and np.any(speed != ids)
    np.testing.assert_array_equal(
        off, annotate_frame(*args, labels="speed", speeds={99: float("nan")})
    )


def test_annotation_speed_units_and_shared_threshold(monkeypatch):
    import cv2
    from pitch_replay import stats

    monkeypatch.setattr(stats, "SPRINT_THRESHOLD_MPS", 4.0, raising=False)
    seen = []
    original = cv2.putText

    def record(image, text, xy, font, size, colour, *args):
        seen.append((text, colour, size))
        return original(image, text, xy, font, size, colour, *args)

    monkeypatch.setattr(cv2, "putText", record)
    image = np.zeros((1080, 1920, 3), np.uint8)
    boxes = pd.DataFrame(
        [[99, 100, 100, 120, 160]], columns=["track_id", "x1", "y1", "x2", "y2"]
    )
    annotate_frame(image, boxes, {99: "home"}, {}, labels="speed", speeds={99: 5.0})
    foreground = [
        (text, size) for text, colour, size in seen if colour == (255, 203, 105)
    ]
    assert "".join(text for text, _ in foreground) == "18 km/h"
    assert foreground[1][1] < foreground[0][1]
    seen.clear()
    annotate_frame(image, boxes, {99: "home"}, {}, labels="id")
    assert {t for t, _, _ in seen} == {"99"}
