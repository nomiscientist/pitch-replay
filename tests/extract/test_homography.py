import numpy as np
import pytest
from pitch_replay.extract.homography import (
    fit_homography,
    project,
    unproject,
    CalibrationError,
)

P = np.array(
    [[-50, -30], [0, -30], [50, -30], [-50, 0], [0, 0], [50, 0], [-50, 30], [50, 30]],
    np.float32,
)
H = np.array([[0.13, 0.02, -60], [0.01, 0.19, -40], [0.00002, 0.0003, 1.0]])


def test_fit_recovers_known_homography():
    im = unproject(H, P) + np.random.default_rng(3).normal(0, 0.5, P.shape)
    fit = fit_homography(im, P)
    grid = np.array(
        [(x, y) for x in np.linspace(-50, 50, 11) for y in np.linspace(-30, 30, 7)]
    )
    assert (
        np.max(np.linalg.norm(project(fit.H, unproject(H, grid)) - grid, axis=1)) < 0.3
    )


def test_fit_rejects_outlier():
    im = unproject(H, P)
    im[0] += 80
    f = fit_homography(im, P)
    assert f.n_inliers == 7
    assert np.max(np.linalg.norm(project(f.H, unproject(H, P)) - P, axis=1)) < 0.5


def test_fewer_than_four_points_raises():
    with pytest.raises(CalibrationError, match="four"):
        fit_homography(P[:3], P[:3])


@pytest.mark.parametrize(
    "points", [[[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 1], [2, 2], [0, 3]]]
)
def test_collinear_points_raise(points):
    with pytest.raises(CalibrationError, match="collinear"):
        fit_homography(points, points)


def test_project_unproject_round_trip():
    np.testing.assert_allclose(project(H, unproject(H, P)), P, atol=1e-4)
