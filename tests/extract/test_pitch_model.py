from pitch_replay.extract.pitch_model import LANDMARKS, landmarks


def test_landmarks_regulation_distances():
    p = LANDMARKS
    assert len(p) >= 35
    assert p["left_penalty_area_top_right"][0] == -36
    assert (
        p["left_penalty_area_bottom_right"][1] - p["left_penalty_area_top_right"][1]
        == 40.32
    )
    assert p["left_goal_area_top_right"] == (-47.0, -9.16)
    assert p["left_penalty_spot"] == (-41.5, 0)
    assert p["centre_circle_top"] == (0, -9.15)
    assert p["halfway_far"][1] == -34
    assert p["halfway_near"][1] == 34


def test_landmarks_scale_with_pitch_size():
    p = landmarks(110, 72)
    assert p["left_corner_far"] == (-55, -36)
    assert p["left_penalty_area_top_right"][0] == -38.5
    assert p["centre_circle_right"] == (9.15, 0)
