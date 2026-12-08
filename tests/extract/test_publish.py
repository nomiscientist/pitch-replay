"""Publication faults must preserve the last completed output (review item 21)."""

from pathlib import Path
import shutil
import pytest
from pitch_replay.extract.pipeline import _publish_artifacts

NAMES = ("match.json", "frames.parquet", "boxes.parquet")


def test_publication_rollback_does_not_depend_on_copying_back(tmp_path, monkeypatch):
    out = tmp_path / "out"
    stage = out / ".staging"
    stage.mkdir(parents=True)
    for name in NAMES:
        (out / name).write_bytes(b"complete " + name.encode())
        (stage / name).write_bytes(b"new " + name.encode())
    before = {name: (out / name).read_bytes() for name in NAMES}
    replace = Path.replace
    copy = shutil.copy2

    def fail_replace(self, target):
        if self == stage / "frames.parquet":
            raise OSError("publication interrupted")
        return replace(self, target)

    def fail_copy_back(source, target, *a, **kw):
        if Path(target).parent == out:
            raise OSError("copy-back unavailable")
        return copy(source, target, *a, **kw)

    monkeypatch.setattr(Path, "replace", fail_replace)
    monkeypatch.setattr(shutil, "copy2", fail_copy_back)
    with pytest.raises(OSError, match="publication interrupted"):
        _publish_artifacts(stage, out)
    assert {name: (out / name).read_bytes() for name in NAMES} == before


def test_interrupted_rollback_keeps_backups_for_next_run(tmp_path, monkeypatch):
    from pitch_replay.extract.pipeline import _recover_artifacts

    out = tmp_path / "out"
    stage = out / ".staging"
    stage.mkdir(parents=True)
    for name in NAMES:
        (out / name).write_bytes(b"complete " + name.encode())
        (stage / name).write_bytes(b"new " + name.encode())
    before = {name: (out / name).read_bytes() for name in NAMES}
    replace = Path.replace

    def interrupted(self, target):
        if self == stage / "frames.parquet" or self.parent.name.startswith(
            ".previous-extract-"
        ):
            raise OSError("interrupted")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            _publish_artifacts(stage, out)
    shutil.rmtree(stage)
    _recover_artifacts(out)
    assert {name: (out / name).read_bytes() for name in NAMES} == before
    assert not list(out.glob(".previous-extract-*"))


def test_interrupted_success_cleanup_cannot_roll_back_a_partial_generation(
    tmp_path, monkeypatch
):
    from pitch_replay.extract.pipeline import _recover_artifacts

    out = tmp_path / "out"
    stage = out / ".staging"
    stage.mkdir(parents=True)
    for name in NAMES:
        (out / name).write_bytes(b"old " + name.encode())
        (stage / name).write_bytes(b"new " + name.encode())
    expected = {name: (stage / name).read_bytes() for name in NAMES}
    rmtree = shutil.rmtree

    def interrupted(path, *a, **kw):
        if Path(path).name.startswith(".previous-extract-"):
            (Path(path) / "match.json").unlink(missing_ok=True)
            raise OSError("cleanup interrupted")
        return rmtree(path, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", interrupted)
        with pytest.raises(OSError, match="cleanup interrupted"):
            _publish_artifacts(stage, out)
    _recover_artifacts(out)
    assert {name: (out / name).read_bytes() for name in NAMES} == expected
