"""Generated fixtures only: a camera pan over known pitch positions."""

import cv2
import numpy as np
import pandas as pd
from pitch_replay.extract.homography import unproject


def make_broadcast(clip, path, size=(960, 540), pan=True, partial_pitch=False):
    w, h = size
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), clip.meta.fps, size
    )
    assert writer.isOpened()
    hs, rows = [], []
    colours = {
        "home": (70, 57, 230),
        "away": (219, 111, 42),
        "referee": (72, 201, 247),
        "ball": (255, 255, 255),
    }
    try:
        for f in range(clip.meta.n_frames):
            # Mild perspective, everything on the pitch remains in frame.
            sx, sy = (w / 65, h / 55) if partial_pitch else (w / 120, h / 86)
            tx = w / 2 + (12 * np.sin(f / clip.meta.fps * 0.3) if pan else 0)
            if partial_pitch:
                tx += w * 0.35
            camera = np.array([[sx, 0.12, tx], [0.0, sy, h / 2], [0.0, 0.0009, 1.0]])
            H = np.linalg.inv(camera)
            hs.append(H)
            image = np.full((h, w, 3), (42, 118, 39), np.uint8)

            def line(points, closed=False):
                px = unproject(H, np.array(points)).round().astype("int32")
                cv2.polylines(image, [px], closed, (225, 235, 225), 2, cv2.LINE_AA)

            line([(-52.5, -34), (52.5, -34), (52.5, 34), (-52.5, 34)], True)
            line([(0, -34), (0, 34)])
            theta = np.linspace(0, 2 * np.pi, 100)
            line(np.column_stack((9.15 * np.cos(theta), 9.15 * np.sin(theta))), True)
            for s in (-1, 1):
                for d, b in ((16.5, 20.16), (5.5, 9.16)):
                    line(
                        [
                            (s * 52.5, -b),
                            (s * (52.5 - d), -b),
                            (s * (52.5 - d), b),
                            (s * 52.5, b),
                        ]
                    )
            # Tiny deterministic grass texture supplies optical-flow features.
            for x in np.arange(-48, 50, 6):
                for y in np.arange(-30, 32, 6):
                    u, v = unproject(H, [[x, y]])[0].round().astype(int)
                    cv2.circle(image, (u, v), 1, (47, 126, 43), -1)
            for r in clip.at(f).itertuples():
                if not r.observed:
                    continue
                x, y = unproject(H, [[r.x, r.y]])[0]
                bw, bh = (4, 4) if r.role == "ball" else (10, 23)
                box = (x - bw / 2, y - bh, x + bw / 2, y)
                if box[2] < 0 or box[0] >= w or box[3] < 0 or box[1] >= h:
                    continue
                rows.append((f, r.track_id, r.role, *box))
                a, b, c, d = map(round, box)
                cv2.rectangle(image, (a, b), (c, d), colours[r.role], -1)
            writer.write(image)
    finally:
        writer.release()
    return hs, pd.DataFrame(
        rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2"]
    )
