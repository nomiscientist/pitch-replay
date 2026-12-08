"""Metre landmarks: top = far side (negative y); bottom = near side (+y).

Left/right are diagram directions, never teams or camera-dependent attack directions.
Box corner suffixes describe the diagram, including the goal-line corners.
Regulation markings retain their dimensions when pitch length/width changes.
"""

import math


def landmarks(
    length: float = 105.0, width: float = 68.0
) -> dict[str, tuple[float, float]]:
    if not math.isfinite(length + width) or length < 40 or width < 41:
        raise ValueError("pitch too small for regulation markings")
    p = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, -width / 2),
        "halfway_near": (0.0, width / 2),
        "halfway_top": (0.0, -width / 2),
        "halfway_bottom": (0.0, width / 2),
    }
    for name, pt in [
        ("top", (0.0, -9.15)),
        ("bottom", (0.0, 9.15)),
        ("left", (-9.15, 0.0)),
        ("right", (9.15, 0.0)),
    ]:
        p["centre_circle_" + name] = pt
    arc_y = math.sqrt(9.15**2 - 5.5**2)
    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        for name, y in [
            ("far", -width / 2),
            ("near", width / 2),
            ("top", -width / 2),
            ("bottom", width / 2),
        ]:
            p[f"{side}_corner_{name}"] = (goal, y)
        p[f"{side}_penalty_spot"] = (goal - sign * 11, 0.0)
        for area, depth, half in [
            ("penalty_area", 16.5, 20.16),
            ("goal_area", 5.5, 9.16),
        ]:
            x0, x1 = sorted((goal, goal - sign * depth))
            for horiz, x in [("left", x0), ("right", x1)]:
                for vert, y in [("top", -half), ("bottom", half)]:
                    p[f"{side}_{area}_{vert}_{horiz}"] = (x, y)
        for name, y in [("far", -arc_y), ("near", arc_y)]:
            p[f"{side}_penalty_arc_{name}"] = (goal - sign * 16.5, y)
    return p


LANDMARKS = landmarks()
