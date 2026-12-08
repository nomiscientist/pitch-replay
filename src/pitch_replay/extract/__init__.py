"""Optional video extraction. Importing this guard never imports video models."""

import importlib.util


class ExtractNotInstalled(RuntimeError):
    """An optional extraction dependency is unavailable."""


def require_extract() -> None:
    if any(
        importlib.util.find_spec(name) is None
        for name in ("cv2", "torch", "rfdetr", "sklearn", "scipy", "supervision")
    ):
        raise ExtractNotInstalled(
            'Install extraction support: pip install "pitch-replay[extract]"'
        )


def import_ultralytics():
    try:
        from ultralytics import YOLO

        return YOLO
    except ImportError as exc:
        raise ExtractNotInstalled(
            "ultralytics is AGPL-3.0, is not installed by pitch-replay; "
            "opt in with: pip install ultralytics"
        ) from exc
