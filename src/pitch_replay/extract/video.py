"""Seekable, window-relative BGR video reader."""

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator
import cv2
import numpy as np
from ..tracking import frame_range


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    n_frames: int
    width: int
    height: int


class VideoReader:
    def __init__(self, path: Path, start_s: float = 0.0, end_s: float | None = None):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"Unreadable video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            self.close()
            raise ValueError(f"Unreadable video frame rate: {path}")
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            self.first, stop = frame_range(n, fps, start_s, end_s)
        except Exception:
            self.close()
            raise
        self.info = VideoInfo(
            self.path,
            fps,
            stop - self.first,
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._next = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._cap.release()

    def read(self, frame: int) -> np.ndarray:
        if not 0 <= frame < self.info.n_frames:
            raise IndexError(f"frame outside video window: {frame}")
        source = self.first + frame
        if self._next != source:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, source)
        ok, image = self._cap.read()
        if not ok:
            raise ValueError(f"Cannot decode video frame {source}: {self.path}")
        self._next = source + 1
        return image

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for frame in range(self.info.n_frames):
            yield frame, self.read(frame)
