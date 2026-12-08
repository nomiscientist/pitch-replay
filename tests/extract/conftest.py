"""Collect extraction tests only when the optional runtime is present."""

import importlib.util

collect_ignore_glob = ["test_*.py"] if importlib.util.find_spec("cv2") is None else []
