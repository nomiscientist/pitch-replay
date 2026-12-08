"""Small deterministic offline demonstration with intentional visibility gaps."""

import numpy as np
import pandas as pd

from .tracking import DEFAULT_TEAM_COLOURS, Clip, FRAME_COLUMNS, MatchMeta, TeamMeta


def synthetic_clip(seconds: float = 10.0, fps: float = 25.0, seed: int = 0) -> Clip:
    if seconds < 0 or not np.isfinite(seconds) or fps <= 0 or not np.isfinite(fps):
        raise ValueError("seconds must be nonnegative and fps positive")
    n = round(seconds * fps)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, 23)
    bases = []
    for team in range(2):
        bases.extend(
            [
                (
                    sign * (42 if i == 0 else 28 - (i - 1) // 4 * 12),
                    0 if i == 0 else ((i - 1) % 4 - 1.5) * 15,
                )
                for i in range(11)
                for sign in [-1 if team == 0 else 1]
            ]
        )
    bases.append((0, -6))
    elapsed = np.zeros(23)
    rows = []
    for frame in range(n):
        positions = []
        for i, (bx, by) in enumerate(bases):
            observed = not (i in (3, 15) and n // 3 <= frame < n // 2)
            if observed and frame:
                elapsed[i] += 1 / fps
            angle = elapsed[i] * 0.35 + phase[i]
            x, y = bx + 3 * np.sin(angle), by + 2 * np.cos(angle)
            positions.append((x, y))
            role = "home" if i < 11 else "away" if i < 22 else "referee"
            rows.append(
                (frame, frame / fps, i + 1, role, x, y, observed, float(observed))
            )
        # Script ownership transfers, including same-team passes and turnovers.
        # These holders stay observed throughout the intentional visibility gaps.
        holders = (5, 6, 9, 16, 17, 20)
        holder = holders[int(frame / fps / 1.2) % len(holders)]
        x, y = positions[holder]
        rows.append((frame, frame / fps, 24, "ball", x + 0.6, y, True, 1.0))
    meta = MatchMeta(
        fps,
        TeamMeta("Home", DEFAULT_TEAM_COLOURS["home"]),
        TeamMeta("Away", DEFAULT_TEAM_COLOURS["away"]),
        f"Synthetic demonstration (seed {seed})",
        n,
        [],
        home_attacks="right",
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))
