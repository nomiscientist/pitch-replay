import cv2
import numpy as np
import pytest
from pitch_replay.export import render_video
from pitch_replay.renderer import RenderOptions
from pitch_replay.extract.pipeline import run_extract, ExtractConfig
from pitch_replay.extract.detect import FakeDetector
from pitch_replay.extract.calibration import KeyframeFlowMapper
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip
from test_calibration import calibration
from synthetic_broadcast import make_broadcast


def test_side_by_side_dimensions_and_frame_count(tmp_path):
    p = tmp_path / "source.mp4"
    hs, b = make_broadcast(synthetic_clip(1.1, 10), p)
    out = tmp_path / "tracking"
    run_extract(
        p,
        out,
        ExtractConfig(
            detector=FakeDetector(b),
            mapper=KeyframeFlowMapper(calibration(hs, 10, [0, 10])),
        ),
    )
    clip = load_clip(out)
    video = render_video(
        clip,
        tmp_path / "out.mp4",
        RenderOptions(width=640, height=180),
        side_by_side=True,
    )
    with VideoReader(video) as r:
        assert (r.info.width, r.info.height, r.info.n_frames) == (640, 180, 11)
        im = r.read(0)
        # Source green and replay's dark canvas must both be present.
        assert im[:, :320].mean() != pytest.approx(im[:, 320:].mean(), abs=2)


def test_side_by_side_missing_video_raises(tmp_path):
    with pytest.raises(ValueError, match="source video"):
        render_video(synthetic_clip(1), tmp_path / "out.mp4", side_by_side=True)
    assert not (tmp_path / "out.mp4").exists()


def test_side_by_side_source_window_offset(tmp_path):
    p = tmp_path / "source.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    for f in range(20):
        w.write(
            np.full((90, 160, 3), (20, 130, 20) if f < 10 else (180, 20, 20), np.uint8)
        )
    w.release()
    c = synthetic_clip(0.3, 10)
    c.meta.source_video = str(p)
    c.meta.video_start_s = 1
    out = render_video(
        c,
        tmp_path / "out.mp4",
        RenderOptions(width=320, height=90, hud=False),
        side_by_side=True,
    )
    with VideoReader(out) as r:
        # BGR left canvas should show the second (blue) half of the source.
        assert r.read(0)[45, 80, 0] > 140


def test_side_by_side_defaults_to_3840_and_annotates_after_resize(
    tmp_path, monkeypatch
):
    import pitch_replay.extract.annotate as ann
    import pitch_replay.export as exp

    p = tmp_path / "source.mp4"
    make_broadcast(synthetic_clip(0.2, 10), p, size=(320, 180))
    c = synthetic_clip(0.2, 10)
    c.meta.source_video = str(p)
    seen = []
    original = ann.annotate_frame

    def record(image, *a, **kw):
        seen.append(image.shape)
        return original(image, *a, **kw)

    monkeypatch.setattr(ann, "annotate_frame", record)
    out = exp.render_video(c, tmp_path / "side.mp4", side_by_side=True)
    with VideoReader(out) as reader:
        assert (reader.info.width, reader.info.height) == (3840, 1080)
    assert seen == [(1080, 1920, 3)] * 2


def test_side_by_side_uses_smoothed_speed_in_resized_source_pane(tmp_path, monkeypatch):
    from pitch_replay.tracking import Clip, save_clip
    from test_stats import point
    from test_tracking import meta, rows
    import pitch_replay.extract.annotate as ann

    c = Clip(meta(60), rows([point(f, f * 0.2, track=99) for f in range(60)]))
    p = tmp_path / "source.mp4"
    _, boxes = make_broadcast(c, p, size=(640, 360))
    c.meta.source_video = str(p)
    folder = tmp_path / "tracking"
    save_clip(c, folder)
    boxes.drop(columns="role").to_parquet(folder / "boxes.parquet", index=False)
    c = load_clip(folder)
    seen = []
    original = ann._label

    def record(image, text, xy, size, *args):
        seen.append((text, image.shape, xy, size))
        return original(image, text, xy, size, *args)

    monkeypatch.setattr(ann, "_label", record)
    out = render_video(
        c,
        tmp_path / "speed.mp4",
        RenderOptions(width=1280, height=360, labels="speed"),
        start_s=1,
        end_s=1.04,
        side_by_side=True,
    )
    assert seen and all(
        t == "18 km/h" and shape == (360, 640, 3) for t, shape, _, _ in seen
    )
    with VideoReader(out) as reader:
        assert reader.info.n_frames == 1
        image = cv2.cvtColor(reader.read(0), cv2.COLOR_BGR2RGB)
        # Pale cyan speed glyphs survive the actual encoder on the source pane.
        delta = np.linalg.norm(image[:, :640].astype(float) - [169, 232, 245], axis=2)
        assert (delta < 55).sum() > 5
