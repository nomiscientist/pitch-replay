from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dependency_docs_match_stock_ffmpeg_policy():
    for name in ("README.md", "docs/dependencies.md"):
        text = (ROOT / name).read_text()
        assert "separate program" in text and "GPL" in text
        assert "scripts/build_ffmpeg.py" not in text
        assert "redistribut" in text.lower()


def test_extract_dependencies_have_one_opencv_and_compatible_tracker_range():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = data["project"]["optional-dependencies"]["extract"]
    assert [d for d in deps if d.startswith("opencv")] == ["opencv-python>=4.10,<5"]
    sv = next(d for d in deps if d.startswith("supervision"))
    assert "==" not in sv and "<0.31" in sv


def test_extractor_docs_describe_actual_sdl_warning():
    for name in ("docs/extract.md", "docs/dependencies.md"):
        text = (ROOT / name).read_text()
        assert "duplicate" in text.lower() and "SDL2" in text
        assert "no crash" in text.lower()
    assert "decoding" in (ROOT / "ROADMAP.md").read_text()


def test_position_docs_explain_conservative_camera_coverage():
    extending = (ROOT / "docs/extending.md").read_text()
    assert "both touchlines" in extending
    assert "five metres" in extending
    assert "source_video" in extending and "re-extract" in extending
    readme = (ROOT / "README.md").read_text()
    assert "typical broadcast camera" in readme and "often hidden" in readme
