import numpy as np
import pytest
from pitch_replay.extract.calibrate_ui import CalibrationSession, run_calibrate
from pitch_replay.extract.video import VideoInfo
from pitch_replay.extract.calibration import save_calibration, load_calibration
from pitch_replay.extract.pitch_model import LANDMARKS
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast


@pytest.fixture
def session(tmp_path):
    return CalibrationSession(VideoInfo(tmp_path / "video.mp4", 25, 251, 960, 540))


def test_default_keyframes_every_4s_include_first_and_last(session):
    assert session.keyframe_frames == [0, 100, 200, 250]


def test_place_advances_active_landmark(session):
    session.select_landmark("left_corner_far")
    session.place(10, 20)
    assert session.to_calibration().keyframes[0].points["left_corner_far"] == (10, 20)
    assert session.active_landmark != "left_corner_far"


def test_remove(session):
    session.select_landmark("centre_spot")
    session.place(100, 100)
    session.remove("centre_spot")
    assert not session.to_calibration().keyframes[0].points


def test_status_reports_fit_after_four_points(session):
    for n in [
        "left_corner_far",
        "right_corner_far",
        "left_corner_near",
        "right_corner_near",
    ]:
        session.select_landmark(n)
        session.place(*LANDMARKS[n])
    assert np.isnan(session.status()[0]["residual_m"])
    assert session.status()[0]["state"] == "fitted"
    assert session.status()[100]["error"]


def test_resume_from_existing(session):
    session.select_landmark("centre_spot")
    session.place(5, 7)
    resumed = CalibrationSession(session.info, existing=session.to_calibration())
    assert resumed.to_calibration() == session.to_calibration()
    resumed.add_keyframe(42)
    assert 42 in resumed.keyframe_frames
    resumed.next_keyframe()
    resumed.prev_keyframe()


def test_to_calibration_round_trip(session, tmp_path):
    session.select_landmark("centre_spot")
    session.place(5, 7)
    p = tmp_path / "partial.json"
    save_calibration(session.to_calibration(), p)
    assert load_calibration(p) == session.to_calibration()


def test_window_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    path = tmp_path / "fake.mp4"
    make_broadcast(synthetic_clip(0.4, 10), path)
    out = tmp_path / "clicks.json"
    run_calibrate(path, out, max_frames=3)
    assert out.exists()


def test_window_resume_source_coordinates(tmp_path, monkeypatch):
    from pitch_replay.extract.calibrate_ui import _run_calibrate
    from pitch_replay.extract.video import VideoReader
    from test_calibration import calibration

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    path = tmp_path / "pan.mp4"
    hs, _ = make_broadcast(synthetic_clip(4.1, 10), path)
    c = calibration(hs, 10, [0, 20, 40])
    out = tmp_path / "cal.json"
    save_calibration(c, out)
    with VideoReader(path, 1, 3) as r:
        _run_calibrate(r, out, max_frames=1)
    assert load_calibration(out) == c


def test_can_remove_unusable_keyframe_and_extract_remaining(session):
    from pitch_replay.extract.calibration import KeyframeFlowMapper

    session.remove_keyframe(100)
    assert 100 not in session.keyframe_frames
    # Retain deliberate calibration errors on any remaining empty keyframe.
    for k in session.calibration.keyframes:
        k.points = {
            n: LANDMARKS[n]
            for n in [
                "left_corner_far",
                "right_corner_far",
                "left_corner_near",
                "right_corner_near",
            ]
        }
    KeyframeFlowMapper(session.to_calibration())


def test_preview_edits_cannot_modify_another_keyframe(session):
    session.select_landmark("centre_spot")
    session.place_on_frame(1, 10, 20)
    assert "centre_spot" not in session.calibration.keyframes[0].points
    assert session.calibration.keyframes[session.current].frame == 1
    assert session.calibration.keyframes[session.current].points["centre_spot"] == (
        10,
        20,
    )
    session.remove_on_frame(2, "centre_spot")
    assert session.calibration.keyframes[session.current].points["centre_spot"] == (
        10,
        20,
    )


def test_auto_advance_and_tab_skip_aliases(session):
    order = []
    for i in range(8):
        order.append(session.active_landmark)
        session.place(i, i)
    assert len({LANDMARKS[n] for n in order}) == len(order)
    session.select_landmark("halfway_top")
    assert session.active_landmark == "halfway_far"
    session.cycle_landmark()
    assert session.active_landmark == "halfway_near"


def test_backspace_undoes_last_placement(session):
    session.select_landmark("centre_spot")
    session.place(1, 2)
    session.place(3, 4)
    session.undo()
    assert session.calibration.keyframes[0].points == {"centre_spot": (1.0, 2.0)}
    session.undo()
    assert session.calibration.keyframes[0].points == {}


def test_click_mapping_letterbox_zoom_and_pan():
    from pitch_replay.extract.calibrate_ui import ImageViewport

    view = ImageViewport((1920, 1080), (10, 50, 800, 600))
    assert view.to_image((410, 350)) == pytest.approx((960, 540))
    assert view.to_image((410, 60)) is None  # letterbox
    point = (1000, 700)
    pixel = view.to_screen(point)
    view.zoom_at(pixel, 2)
    assert view.to_image(pixel) == pytest.approx(point)
    view.pan(50, -30)
    assert view.to_image(view.to_screen(point)) == pytest.approx(point)


def test_nudge_confirms_point(session):
    k = session.calibration.keyframes[0]
    k.points = {"centre_spot": (1, 2)}
    k.confirmed = []
    session.nudge(1, -1)
    assert k.points["centre_spot"] == (2, 1) and k.confirmed == ["centre_spot"]


def test_loop_decodes_frame_once_and_only_refits_edits(tmp_path, monkeypatch):
    from pitch_replay.extract.calibrate_ui import _run_calibrate
    from pitch_replay.extract.video import VideoReader

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    path = tmp_path / "tiny.mp4"
    make_broadcast(synthetic_clip(0.4, 10), path)
    calls = []
    original = VideoReader.read

    def read(self, f):
        calls.append(f)
        return original(self, f)

    monkeypatch.setattr(VideoReader, "read", read)
    with VideoReader(path) as r:
        _run_calibrate(r, tmp_path / "c.json", max_frames=4)
    assert calls == [0]
