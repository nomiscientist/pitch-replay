import numpy as np
import pytest
from pitch_replay.extract.homography import project
from test_pipeline import setup  # noqa: F401  (pytest fixture)


def contains(polygon, points):
    edges = np.roll(polygon, -1, axis=0) - polygon
    d = points[:, None, :] - polygon
    cross = edges[:, 0] * d[:, :, 1] - edges[:, 1] * d[:, :, 0]
    return (cross >= -1e-7).all(axis=1) | (cross <= 1e-7).all(axis=1)


@pytest.mark.parametrize(
    "P",
    [
        np.array([[12.0, 2, 640], [0, 8, 360], [0.002, 0.004, 1]]),
        np.array([[12.0, 1, 640], [0, 3, 100], [0, 0.06, 1]]),
    ],
)
def test_broadcast_view_grid_and_horizon(P):
    from pitch_replay.extract.homography import visible_polygon

    H = np.linalg.inv(P)
    polygon = visible_polygon(H, 1280, 720, 105, 68)
    assert polygon is not None and 3 <= len(polygon) <= 8
    grid = np.array(
        [(x, y) for x in np.arange(-51.5, 52.5, 2) for y in np.arange(-33, 34, 2)]
    )
    homogeneous = np.column_stack([grid, np.ones(len(grid))]) @ P.T
    image = project(P, grid)
    expected = (
        (homogeneous[:, 2] > 0)
        & (image[:, 0] >= 0)
        & (image[:, 0] <= 1280)
        & (image[:, 1] >= 0)
        & (image[:, 1] <= 720)
    )
    assert np.mean(contains(polygon, grid) == expected) >= 0.99
    np.testing.assert_allclose(visible_polygon(-H, 1280, 720, 105, 68), polygon)


def test_pipeline_publishes_and_caches_view(setup):
    from pitch_replay.extract.pipeline import run_extract
    from pitch_replay.tracking import load_clip

    _, video, _, cfg, out = setup
    clip = run_extract(video, out, cfg)
    assert len(clip.view) == sum(clip.usable(f) for f in range(clip.meta.n_frames))
    assert (out / "view.parquet").exists()
    loaded = load_clip(out)
    np.testing.assert_allclose(clip.visible_polygon(0), loaded.visible_polygon(0))

    def fail(*args):
        raise AssertionError("view should be cached")

    # Mapping and view stage caches must both survive reruns.
    cfg.mapper.map_frames = fail
    import pitch_replay.extract.pipeline as pipeline

    original = pipeline.visible_polygon
    pipeline.visible_polygon = fail
    try:
        again = run_extract(video, out, cfg)
    finally:
        pipeline.visible_polygon = original
    assert len(again.view) == len(clip.view)


def test_visible_ground_when_image_centre_is_above_horizon():
    from pitch_replay.extract.homography import visible_polygon

    P = np.array([[12.0, 0, 640], [0, -5, 600], [0, -0.01, 1.0]])
    H = np.linalg.inv(P)
    grid = np.array(
        [(x, y) for x in np.arange(-51, 52, 2) for y in np.arange(-33, 34, 2)]
    )
    image = project(P, grid)
    expected = (
        (image[:, 0] >= 0)
        & (image[:, 0] <= 1280)
        & (image[:, 1] >= 0)
        & (image[:, 1] <= 720)
    )
    assert expected.any()
    for matrix in (H, -H):
        polygon = visible_polygon(matrix, 1280, 720)
        assert polygon is not None
        np.testing.assert_array_equal(contains(polygon, grid), expected)


def test_camera_facing_away_does_not_show_pitch_behind_it():
    from pitch_replay.extract.homography import visible_polygon

    centre = np.array([0.0, 64.0, 20.0])
    target = np.array([0.0, 1000.0, 0.0])
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.vstack([x, y, z])
    intrinsics = np.array([[640.0, 0, 640.0], [0, 640.0, 360.0], [0, 0, 1.0]])
    camera = intrinsics @ np.column_stack([rotation, -rotation @ centre])
    P = camera[:, [0, 1, 3]]
    assert visible_polygon(np.linalg.inv(P), 1280, 720) is None
