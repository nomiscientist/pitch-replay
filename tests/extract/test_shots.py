import cv2
import numpy as np
from pitch_replay.extract.shots import find_segments
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast


def source(tmp_path, seconds=6, grey=None):
    p = tmp_path / "wide.mp4"
    make_broadcast(synthetic_clip(seconds, 10), p)
    if grey is None:
        return p
    q = tmp_path / "cut.mp4"
    writer = cv2.VideoWriter(str(q), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    with VideoReader(p) as r:
        for f, im in r:
            writer.write(np.full_like(im, 110) if grey[0] <= f < grey[1] else im)
    writer.release()
    return q


def test_single_shot_is_one_usable_segment(tmp_path):
    with VideoReader(source(tmp_path)) as r:
        s = find_segments(r)
    assert len(s) == 1 and s[0].usable


def test_cut_to_non_grass_makes_unusable_middle(tmp_path):
    with VideoReader(source(tmp_path, grey=(20, 40))) as r:
        s = find_segments(r)
    assert [(x.start_frame, x.end_frame, x.usable) for x in s] == [
        (0, 19, True),
        (20, 39, False),
        (40, 59, True),
    ]


def test_segments_tile_clip(tmp_path):
    with VideoReader(source(tmp_path, grey=(20, 40))) as r:
        s = find_segments(r)
        assert [f for x in s for f in range(x.start_frame, x.end_frame + 1)] == list(
            range(r.info.n_frames)
        )


def test_short_segment_is_unusable(tmp_path):
    with VideoReader(source(tmp_path, 0.5)) as r:
        assert not find_segments(r)[0].usable


def test_slow_pan_is_not_a_cut(tmp_path):
    with VideoReader(source(tmp_path)) as r:
        assert len(find_segments(r)) == 1


def test_cut_between_grass_shots_resets_tracking(tmp_path):
    p = source(tmp_path)
    q = tmp_path / "zoom.mp4"
    writer = cv2.VideoWriter(str(q), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    with VideoReader(p) as r:
        for f, im in r:
            writer.write(
                cv2.resize(im[180:360, 320:640], (960, 540)) if 20 <= f < 40 else im
            )
    writer.release()
    with VideoReader(q) as r:
        segs = find_segments(r)
    assert [s.start_frame for s in segs] == [0, 20, 40]
