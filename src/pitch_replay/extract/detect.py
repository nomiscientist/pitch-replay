"""Replaceable detectors exchanging BGR input and plain detection tables."""

from pathlib import Path
from typing import Protocol
from collections.abc import Iterable
import cv2
import numpy as np
import pandas as pd
from . import import_ultralytics
from .device import select_device

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


class Detector(Protocol):
    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame: ...


class RFDetrDetector:
    def __init__(
        self,
        size: str = "nano",
        resolution: int = 768,
        device: str = "auto",
        person_conf: float = 0.3,
        ball_conf: float = 0.15,
        weights: Path | None = None,
        class_map: dict[int, str] | None = None,
        batch: int = 4,
    ):
        if size not in ("nano", "small", "medium", "large"):
            raise ValueError("Apache sizes: nano, small, medium, large")
        if batch < 1 or resolution < 1:
            raise ValueError("batch and resolution must be positive")
        self.size, self.resolution, self.device = size, resolution, device
        self.person_conf, self.ball_conf, self.weights = person_conf, ball_conf, weights
        self.class_map = (
            class_map if class_map is not None else {1: "person", 37: "ball"}
        )
        self.batch = batch
        self._model = None

    def _load(self):
        if self._model is None:
            import rfdetr

            cls = getattr(
                rfdetr,
                {
                    "nano": "RFDETRNano",
                    "small": "RFDETRSmall",
                    "medium": "RFDETRMedium",
                    "large": "RFDETRLarge",
                }[self.size],
            )
            kwargs = {
                "resolution": self.resolution,
                "device": select_device(self.device),
            }
            if self.weights is not None:
                kwargs["pretrain_weights"] = str(Path(self.weights).resolve())
            self._model = cls(**kwargs)
        return self._model

    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame:
        rows, pending = [], []

        def flush():
            model = self._load()
            predictions = model.predict(
                [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in pending],
                threshold=min(self.person_conf, self.ball_conf),
            )
            if not isinstance(predictions, list):
                predictions = [predictions]
            for (f, _), det in zip(pending, predictions, strict=True):
                for box, conf, category in zip(det.xyxy, det.confidence, det.class_id):
                    role = self.class_map.get(int(category))
                    threshold = self.ball_conf if role == "ball" else self.person_conf
                    if (
                        role in ("person", "ball", "referee", "goalkeeper")
                        and conf >= threshold
                    ):
                        rows.append((f, *map(float, box), float(conf), role))
            pending.clear()

        for item in frames:
            pending.append(item)
            if len(pending) == self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class UltralyticsDetector:
    def __init__(
        self,
        weights: Path,
        device: str = "auto",
        imgsz: int = 1280,
        class_map: dict[int, str] | None = None,
    ):
        self.model = import_ultralytics()(str(weights))
        self.weights, self.device, self.imgsz = Path(weights), device, imgsz
        # Standard COCO YOLO indices; custom football models should supply a map.
        self.class_map = (
            class_map if class_map is not None else {0: "person", 32: "ball"}
        )

    def detect(self, frames):
        from .auto_pitch import as_numpy

        rows = []
        for f, image in frames:
            prediction = self.model.predict(
                image,
                device=select_device(self.device),
                imgsz=self.imgsz,
                conf=0.15,
                verbose=False,
            )[0]
            boxes = prediction.boxes
            if boxes is None:
                continue
            for box, conf, c in zip(
                as_numpy(boxes.xyxy), as_numpy(boxes.conf), as_numpy(boxes.cls)
            ):
                name = self.class_map.get(int(c))
                if name in ("person", "ball", "referee", "goalkeeper"):
                    rows.append((f, *box, float(conf), name))
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class FakeDetector:
    def __init__(self, boxes: pd.DataFrame, drop_ball_every: int = 0):
        self.boxes, self.drop_ball_every = boxes.copy(), drop_ball_every

    def detect(self, frames):
        selected = {f for f, _ in frames}
        df = self.boxes.loc[self.boxes.frame.isin(selected)].copy()
        if "cls" not in df:
            df["cls"] = df.role.map(
                {"ball": "ball", "referee": "referee", "goalkeeper": "goalkeeper"}
            ).fillna("person")
        if "confidence" not in df:
            df["confidence"] = 1.0
        if self.drop_ball_every:
            df = df.loc[~(df.cls.eq("ball") & df.frame.mod(self.drop_ball_every).eq(0))]
        return df.reindex(columns=DET_COLUMNS).reset_index(drop=True)
