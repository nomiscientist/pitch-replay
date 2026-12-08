"""Robust image-to-pitch homographies with pixel-domain RANSAC."""

from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np


class CalibrationError(ValueError):
    """Landmarks cannot determine a trustworthy planar camera mapping."""


@dataclass(frozen=True)
class HomographyFit:
    H: np.ndarray
    n_inliers: int
    residual_m: float


def project(H: np.ndarray, image_pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    q = np.column_stack((pts, np.ones(len(pts)))) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:]


def unproject(H: np.ndarray, pitch_pts: np.ndarray) -> np.ndarray:
    return project(np.linalg.inv(H), pitch_pts)


def _normalise(p):
    centred = p - p.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(centred**2, axis=1)))
    return centred / max(scale, 1e-15)


def _general_position(a, b):
    # A rank-two cloud can still have three collinear members of its only
    # four-point basis. Require ONE shared, well-spread projective basis.
    aa, bb = _normalise(a), _normalise(b)

    def area(p, ids):
        u, v, w = p[list(ids)]
        d, e = v - u, w - u
        return abs(d[0] * e[1] - d[1] * e[0])

    for ids in combinations(range(len(a)), 4):
        if all(area(p, tri) > 1e-4 for p in (aa, bb) for tri in combinations(ids, 3)):
            return True
    return False


def _checked_inverse(inverse, a, b):
    if inverse is None:
        raise CalibrationError("degenerate homography")
    try:
        H = np.linalg.inv(inverse)
        H /= H[2, 2]

        # Conditioning in normalised coordinates is independent of pixel units
        # and the origin of the pitch. Raw matrix condition numbers are not.
        def transform(p):
            scale = np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1)))
            return np.array(
                [
                    [1 / scale, 0, -p[:, 0].mean() / scale],
                    [0, 1 / scale, -p[:, 1].mean() / scale],
                    [0, 0, 1.0],
                ]
            )

        normal = transform(b) @ H @ np.linalg.inv(transform(a))
        if not np.isfinite(H).all() or np.linalg.cond(normal) > 1e6:
            raise CalibrationError("ill-conditioned homography")
        denom = np.column_stack((a, np.ones(len(a)))) @ H[2]
        if np.median(denom) < 0:
            H = -H
            denom = -denom
        if (denom <= 0).any():
            raise CalibrationError("degenerate homography horizon")
        if np.linalg.det(H) <= 0:
            raise CalibrationError("reflected homography")
        return H
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("degenerate homography") from exc


def fit_homography(image_pts, pitch_pts, ransac_px: float = 6.0) -> HomographyFit:
    a, b = (
        np.asarray(image_pts, dtype=np.float64),
        np.asarray(pitch_pts, dtype=np.float64),
    )
    if len(a) < 4 or len(b) < 4:
        raise CalibrationError("at least four landmarks required")
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 2
        or not np.isfinite([a, b]).all()
    ):
        raise CalibrationError("landmarks must be matching finite N x 2 arrays")
    # Alias names do not supply independent constraints.
    _, ids = np.unique(b, axis=0, return_index=True)
    a, b = a[np.sort(ids)], b[np.sort(ids)]
    if len(a) < 4 or not _general_position(a, b):
        raise CalibrationError(
            "collinear or degenerate landmark basis (no four with no three collinear)"
        )
    inverse, mask = cv2.findHomography(b, a, cv2.RANSAC, ransac_px)
    n = 0 if mask is None else int(mask.sum())
    if n < (5 if len(a) > 4 else 4) or n / len(a) < 0.7:
        raise CalibrationError(
            f"insufficient inliers: {n}/{len(a)} (need five and 70% for redundant fits)"
        )
    good = mask.ravel().astype(bool)
    if not _general_position(a[good], b[good]):
        raise CalibrationError("degenerate inlier basis")
    H = _checked_inverse(inverse, a, b)
    # Never assess a clicked point using a model fitted to that same point.
    # Include outliers, rather than silently reporting only RANSAC's inliers.
    errors = []
    if len(a) > 4:
        for i in range(len(a)):
            keep = np.arange(len(a)) != i
            if not _general_position(a[keep], b[keep]):
                errors.append(float("inf"))
                continue
            inv, _ = cv2.findHomography(b[keep], a[keep], 0)
            try:
                held = _checked_inverse(inv, a[keep], b[keep])
                errors.append(
                    float(np.linalg.norm(project(held, a[i : i + 1])[0] - b[i]))
                )
            except CalibrationError:
                errors.append(float("inf"))
    residual = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")
    return HomographyFit(H, n, residual)


def visible_polygon(
    H_image_to_pitch, image_width, image_height, pitch_length=105.0, pitch_width=68.0
):
    """Clip the pitch in homogeneous coordinates, including cameras with a horizon."""
    try:
        P = np.linalg.inv(H_image_to_pitch)
        # Ground is below the horizon, even when the image centre is sky.
        centre = H_image_to_pitch @ [image_width / 2, image_height, 1.0]
        if not np.isfinite(centre).all() or abs(centre[2]) < 1e-12:
            return None
        if (P @ (centre / centre[2]))[2] < 0:
            P = -P
    except np.linalg.LinAlgError:
        return None
    return _clip_camera(P, image_width, image_height, pitch_length, pitch_width)


def _clip_camera(P, image_width, image_height, pitch_length, pitch_width):
    l, w = pitch_length / 2, pitch_width / 2
    polygon = np.array([[-l, -w], [l, -w], [l, w], [-l, w]])
    for plane in (
        P[2],
        P[0],
        image_width * P[2] - P[0],
        P[1],
        image_height * P[2] - P[1],
    ):
        result = []
        if len(polygon) < 3:
            return None
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            da, db = np.dot(plane, [*a, 1]), np.dot(plane, [*b, 1])
            if da >= 0:
                result.append(a)
            if (da >= 0) != (db >= 0):
                result.append(a + (b - a) * (da / (da - db)))
        polygon = np.array(result)
    if len(polygon) < 3:
        return None
    # Coincident clipping boundaries can introduce duplicate vertices.
    keep = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1) > 1e-7
    polygon = polygon[keep]
    if len(polygon) < 3:
        return None
    area = abs(
        np.sum(
            polygon[:, 0] * np.roll(polygon[:, 1], -1)
            - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        )
    )
    return polygon if area > 1e-8 else None
