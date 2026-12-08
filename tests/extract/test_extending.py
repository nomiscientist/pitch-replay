from pathlib import Path
import re
import numpy as np
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.renderer import RenderOptions
from pitch_replay.tracking import Segment


def test_extending_examples_run():
    doc = (Path(__file__).resolve().parents[2] / "docs/extending.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", doc, re.S)
    assert len(blocks) == 4
    ns = {}
    for block in blocks:
        exec(block, ns)
    assert list(ns["EmptyDetector"]().detect([(0, np.zeros((2, 2, 3), np.uint8))])) == [
        "frame",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "cls",
    ]
    from types import SimpleNamespace

    maps = ns["FixedMapper"](np.eye(3)).map_frames(
        SimpleNamespace(info=SimpleNamespace(n_frames=3)),
        [Segment(0, 1, True), Segment(2, 2, False)],
    )
    assert [m.usable for m in maps] == [True, True, False]
    clip = synthetic_clip(0.3)
    assert ns["visible_counts"](clip).iloc[0] == 23
    im = ns["CentreMarker"](clip).frame_image(
        0, RenderOptions(width=320, height=180, hud=False)
    )
    assert ((im == [255, 220, 60]).all(axis=2)).sum() >= 9
