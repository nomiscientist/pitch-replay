import pytest

from pitch_replay.playback import Playback, SPEEDS


def test_tick_advances_by_speed():
    p = Playback(1000, 25)
    p.set_speed(2)
    p.tick(0.5)
    assert p.position == 25 and p.frame == 25


def test_paused_does_not_advance():
    p = Playback(100, 25)
    p.toggle_pause()
    p.tick(1)
    assert p.frame == 0


def test_clamps_at_end_and_pauses():
    p = Playback(100, 25)
    p.tick(100)
    assert p.frame == 99 and p.position == 99 and p.paused
    p.tick(100)
    assert p.frame == 99


def test_seek_clamps_at_both_ends():
    p = Playback(100, 25)
    p.seek(-100)
    assert p.frame == 0 and p.position == 0
    p.seek(100)
    assert p.frame == 99 and p.paused


def test_faster_slower_stop_at_limits():
    p = Playback(100, 25)
    for _ in range(20):
        p.faster()
    assert p.speed == SPEEDS[-1]
    for _ in range(20):
        p.slower()
    assert p.speed == SPEEDS[0]


def test_restart():
    p = Playback(100, 25)
    p.tick(100)
    p.restart()
    assert p.position == 0 and not p.paused


def test_zero_frame_clip_playback():
    p = Playback(0, 25)
    p.tick(100)
    p.seek(-100)
    p.restart()
    assert p.frame == 0 and p.position == 0 and p.paused


def test_invalid_speed():
    with pytest.raises(ValueError):
        Playback(10, 25).set_speed(-1)
