from datetime import timedelta

import numpy as np
import pytest
from kloppy.domain import (
    DatasetFlag,
    Frame,
    Ground,
    Metadata,
    MetricaCoordinateSystem,
    Orientation,
    Period,
    Player,
    PlayerData,
    Point,
    Point3D,
    Provider,
    Team,
    TrackingDataset,
)

from pitch_replay.importers import clip_from_kloppy, import_open_data
from pitch_replay.tracking import validate_frames


def tiny_dataset():
    home, away = Team("h", "Home", Ground.HOME), Team("a", "Away", Ground.AWAY)
    p = Player("p", home, 1)
    q = Player("q", away, 2)
    never = Player("never", home, 3)
    home.players = [p, never]
    away.players = [q]
    period = Period(1, timedelta(0), timedelta(seconds=1))
    cs = MetricaCoordinateSystem()
    meta = Metadata(
        [period],
        [home, away],
        cs,
        cs.pitch_dimensions,
        Orientation.HOME_AWAY,
        DatasetFlag(0),
        Provider.METRICA,
        frame_rate=25,
    )
    records = []
    for i in range(4):
        coords = {q: PlayerData(Point(1, 1))}
        if i == 0:
            coords[p] = PlayerData(Point(0.5, 0.5))
        elif i == 2:
            coords[p] = PlayerData(Point(float("nan"), float("nan")))
        elif i == 3:
            coords[p] = PlayerData(Point(0.6, 0.5))
        records.append(
            Frame(
                period,
                timedelta(seconds=i / 25),
                [],
                None,
                None,
                100 + i,
                coords,
                {},
                Point3D(0.5, 0.5, 0),
            )
        )
    return TrackingDataset(records, meta)


def test_clip_from_kloppy_coordinates_centred_metres():
    clip = clip_from_kloppy(tiny_dataset())
    home = clip.at(0).query("role == 'home'").iloc[0]
    away = clip.at(0).query("role == 'away'").iloc[0]
    assert (home.x, home.y) == (0, 0)
    np.testing.assert_allclose([away.x, away.y], [52.5, 34])


def test_clip_from_kloppy_roles_and_ball():
    clip = clip_from_kloppy(tiny_dataset())
    assert set(clip.at(0).role) == {"home", "away", "ball"}
    assert clip.meta.home.colour == "#E63946"
    assert clip.meta.away.colour == "#2A6FDB"
    assert (clip.frames.confidence == clip.frames.observed.astype(float)).all()


def test_missing_coords_become_unobserved_at_last_position():
    clip = clip_from_kloppy(tiny_dataset())
    home = clip.frames.query("role == 'home'")
    assert home.observed.tolist() == [True, False, False, True]
    assert home.x.tolist()[:3] == [0, 0, 0]


def test_never_seen_player_has_no_rows():
    clip = clip_from_kloppy(tiny_dataset())
    assert len(clip.at(0)) == 3
    assert clip.frames.query("role == 'home'").track_id.nunique() == 1


def test_window_renumbers_frames_from_zero():
    clip = clip_from_kloppy(tiny_dataset(), 0.04, 0.12)
    assert clip.meta.n_frames == 2
    assert sorted(clip.frames.frame.unique()) == [0, 1]
    assert sorted(clip.frames.t.unique()) == [0, 0.04]
    # Carry history into the cut without claiming a new measurement.
    assert not clip.at(0).query("role == 'home'").observed.any()


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="metrica.*skillcorner"):
        import_open_data("other", 1)


@pytest.mark.network
def test_import_metrica_five_seconds(tmp_path, monkeypatch):
    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path))
    clip = import_open_data("metrica", 1, end_s=5)
    assert clip.meta.n_frames == 125
    assert len(clip.frames) > 1000
    validate_frames(clip.frames, clip.meta)


def test_loader_cache_uses_override_across_cwd_and_config_restored(
    tmp_path, monkeypatch
):
    from kloppy import metrica
    from kloppy.config import get_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path / "chosen"))
    previous = get_config("cache")
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        assert str(tmp_path / "chosen" / "raw") in get_config("cache")
        return tiny_dataset()

    monkeypatch.setattr(metrica, "load_open_data", load)
    clip = import_open_data("metrica", 1, end_s=0.12)
    assert get_config("cache") == previous
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert import_open_data("metrica", 1, end_s=0.12).meta == clip.meta
    assert len(calls) == 1


def test_skillcorner_extrapolated_players_and_ball_are_not_measurements(
    tmp_path, monkeypatch
):
    import json
    from kloppy import skillcorner

    dataset = tiny_dataset()
    dataset.metadata.provider = Provider.SKILLCORNER
    home = dataset.metadata.teams[0].players[0]
    dataset.records[1].players_data[home] = PlayerData(Point(0.9, 0.9))
    dataset.records[1].ball_coordinates = Point3D(0.9, 0.9, 0)
    raw = []
    for i, record in enumerate(dataset.records):
        raw.append(
            {
                "frame": record.frame_id,
                "player_data": [
                    {
                        "player_id": p.player_id,
                        "is_detected": (p == home and i == 0) or i == 3,
                    }
                    for p in record.players_data
                ],
                "ball_data": {"is_detected": i != 1},
            }
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path / "chosen"))

    def load(**kwargs):
        from kloppy.config import get_config
        from pathlib import Path

        cache = Path(get_config("cache"))
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "arbitrary-cached-filename").write_text(
            "\n".join(json.dumps(item) for item in raw)
        )
        return dataset

    monkeypatch.setattr(skillcorner, "load_open_data", load)

    def no_refetch(*args, **kwargs):
        pytest.fail(
            "must use the file already in kloppy's cache, with no reconstructed URL"
        )

    monkeypatch.setattr("kloppy.io.open_as_file", no_refetch)
    c = import_open_data("skillcorner", "test", end_s=0.16)
    h = c.frames.query("role == 'home'")
    assert h.observed.tolist() == [True, False, False, True]
    assert h.x.tolist()[:3] == [0, 0, 0]
    assert c.frames.query("role == 'away'").frame.tolist() == [3]
    balls = c.frames.query("role == 'ball'")
    assert balls.observed.tolist() == [True, False, True, True]
    assert balls.x.tolist()[:2] == [0, 0]


def test_skillcorner_dataset_without_visibility_is_rejected():
    dataset = tiny_dataset()
    dataset.metadata.provider = Provider.SKILLCORNER
    with pytest.raises(ValueError, match="visibility"):
        clip_from_kloppy(dataset)


@pytest.mark.parametrize(
    "start,end",
    [(0, float("inf")), (0, float("nan")), (float("nan"), 1), (-1, 1), (2, 1)],
)
def test_import_window_validated_before_network(start, end, tmp_path, monkeypatch):
    from kloppy import metrica

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(metrica, "load_open_data", lambda **kw: calls.append(kw))
    with pytest.raises(ValueError, match="time window"):
        import_open_data("metrica", 1, start, end)
    assert calls == []


def test_bottom_to_top_coordinates_flip_y_for_players_and_ball():
    from kloppy.domain import SkillCornerCoordinateSystem

    dataset = tiny_dataset()
    cs = SkillCornerCoordinateSystem(pitch_length=105, pitch_width=68)
    dataset.metadata.coordinate_system = cs
    dataset.metadata.pitch_dimensions = cs.pitch_dimensions
    record = dataset.records[0]
    for data in record.players_data.values():
        data.coordinates = Point(20, 12)
    record.ball_coordinates = Point3D(-5, -8, 0)
    c = clip_from_kloppy(dataset)
    np.testing.assert_allclose(
        c.at(0).query("role != 'ball'")[["x", "y"]], [[20, -12], [20, -12]]
    )
    np.testing.assert_allclose(c.at(0).query("role == 'ball'")[["x", "y"]], [[-5, 8]])


def test_network_download_uses_empty_cache(tmp_path, monkeypatch):
    from pitch_replay.synthetic import synthetic_clip

    def download(*args, **kwargs):
        import os

        chosen = os.environ.get("PITCH_REPLAY_CACHE")
        assert chosen == str(tmp_path), "network test must choose a fresh cache"
        assert not list(tmp_path.iterdir())
        return synthetic_clip(5)

    monkeypatch.setattr("test_importers.import_open_data", download)
    test_import_metrica_five_seconds(tmp_path, monkeypatch)


def test_import_cache_published_atomically_after_interruption(tmp_path, monkeypatch):
    from kloppy import metrica
    from pitch_replay import importers
    from pitch_replay.tracking import save_clip

    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path))
    monkeypatch.setattr(metrica, "load_open_data", lambda **kwargs: tiny_dataset())

    def interrupted(clip, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "match.json").write_text("{}")
        raise KeyboardInterrupt()

    monkeypatch.setattr(importers, "save_clip", interrupted)
    with pytest.raises(KeyboardInterrupt):
        import_open_data("metrica", "atomic", end_s=0.12)
    assert not list(tmp_path.glob("*/match.json")), (
        "incomplete imports must not be published"
    )
    monkeypatch.setattr(importers, "save_clip", save_clip)
    assert import_open_data("metrica", "atomic", end_s=0.12).meta.n_frames == 3


def test_import_cache_key_includes_package_version(tmp_path, monkeypatch):
    from kloppy import metrica
    from pitch_replay import importers

    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path))
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return tiny_dataset()

    monkeypatch.setattr(metrica, "load_open_data", load)
    monkeypatch.setattr(importers, "__version__", "first", raising=False)
    import_open_data("metrica", "versioned", end_s=0.12)
    monkeypatch.setattr(importers, "__version__", "second")
    import_open_data("metrica", "versioned", end_s=0.12)
    assert len(calls) == 2


def test_skillcorner_flags_from_loader_skip_raw_restore(tmp_path, monkeypatch):
    from kloppy import skillcorner

    dataset = tiny_dataset()
    dataset.metadata.provider = Provider.SKILLCORNER
    for record in dataset.records:
        for data in record.players_data.values():
            data.other_data["is_detected"] = True
        record.other_data["ball_is_detected"] = False
    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path))
    monkeypatch.setattr(skillcorner, "load_open_data", lambda **kwargs: dataset)

    def no_io(*args, **kwargs):
        pytest.fail("visibility supplied by kloppy must not cause another raw read")

    monkeypatch.setattr("kloppy.io.open_as_file", no_io)
    assert (
        import_open_data("skillcorner", "flagged", end_s=0.12)
        .frames.query("role == 'ball'")
        .empty
    )


def test_old_import_cache_without_direction_is_invalidated(tmp_path, monkeypatch):
    from hashlib import sha256
    from pitch_replay import __version__
    from pitch_replay.tracking import save_clip
    from kloppy import metrica

    monkeypatch.setenv("PITCH_REPLAY_CACHE", str(tmp_path))
    old_key = sha256(f"{__version__}:metrica:1:0.0:60.0".encode()).hexdigest()[:24]
    old = clip_from_kloppy(tiny_dataset())
    old.meta.home_attacks = None
    save_clip(old, tmp_path / old_key)
    monkeypatch.setattr(metrica, "load_open_data", lambda **kw: tiny_dataset())
    assert import_open_data("metrica", 1).meta.home_attacks == "right"

    # Subsequent requests must use the newly published cache.
    def fail(**kw):
        raise AssertionError("converted cache was not reused")

    monkeypatch.setattr(metrica, "load_open_data", fail)
    assert import_open_data("metrica", 1).meta.home_attacks == "right"
