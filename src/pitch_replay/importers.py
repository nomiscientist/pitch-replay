"""Open tracking data enters the same Clip contract as any future extractor."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import __version__
from .tracking import (
    DEFAULT_TEAM_COLOURS,
    Clip,
    FRAME_COLUMNS,
    MatchMeta,
    TeamMeta,
    cache_dir,
    frame_range,
    load_clip,
    save_clip,
)


def clip_from_kloppy(dataset, start_s: float = 0.0, end_s: float | None = None) -> Clip:
    from kloppy.domain import Ground, Unit, Provider, VerticalOrientation

    frame_range(None, 1, start_s, end_s)
    metadata = dataset.metadata
    fps = float(metadata.frame_rate or 25.0)
    dims = metadata.pitch_dimensions
    factor = (
        0.9144
        if dims.unit == Unit.YARDS
        else 0.01
        if dims.unit == Unit.CENTIMETERS
        else 1
    )
    length = float(dims.pitch_length or (dims.x_dim.max - dims.x_dim.min) * factor)
    width = float(dims.pitch_width or (dims.y_dim.max - dims.y_dim.min) * factor)
    teams = {team.ground: team for team in metadata.teams}
    home = teams.get(Ground.HOME)
    away = teams.get(Ground.AWAY)
    records = list(dataset.records)
    if metadata.provider == Provider.SKILLCORNER:
        for record in records:
            if any(
                "is_detected" not in data.other_data
                for data in record.players_data.values()
            ) or (
                record.ball_coordinates is not None
                and "ball_is_detected" not in record.other_data
            ):
                raise ValueError(
                    "SkillCorner visibility flags missing; use import_open_data to preserve raw detections"
                )

    def timestamp(record):
        # Kloppy timestamps are period-relative. Period starts provide match time.
        start = record.period.start_timestamp
        return record.timestamp.total_seconds() + (
            start.total_seconds() if hasattr(start, "total_seconds") else 0
        )

    origin = timestamp(records[0]) if records else 0
    times = [timestamp(record) - origin for record in records]
    available = round(times[-1] * fps) + 1 if times else 0
    first, stop = frame_range(available, fps, start_s, end_s)
    n_frames = max(0, stop - first)
    ids, last, rows = {}, {}, []

    def coordinates(point):
        if point is None or not np.isfinite([point.x, point.y]).all():
            return None
        x = (point.x - dims.x_dim.min) / (
            dims.x_dim.max - dims.x_dim.min
        ) * length - length / 2
        y = (point.y - dims.y_dim.min) / (
            dims.y_dim.max - dims.y_dim.min
        ) * width - width / 2
        if (
            metadata.coordinate_system.vertical_orientation
            == VerticalOrientation.BOTTOM_TO_TOP
        ):
            y = -y
        return x, y

    for record, t in zip(records, times):
        source_frame = round(t * fps)
        if source_frame >= stop:
            break
        current = {}
        for player, data in record.players_data.items():
            if player not in ids:
                ids[player] = len(ids) + 1
            role = (
                "home"
                if player.team.ground == Ground.HOME
                else "away"
                if player.team.ground == Ground.AWAY
                else "unknown"
            )
            detected = (
                data is not None and data.other_data.get("is_detected", True) is True
            )
            pos = coordinates(data.coordinates) if detected else None
            if pos is not None:
                last[player] = (pos, role)
                current[player] = True
        ball = (
            coordinates(record.ball_coordinates)
            if record.other_data.get("ball_is_detected", True) is True
            else None
        )
        if ball is not None:
            last[None] = (ball, "ball")
            current[None] = True
        if source_frame < first:
            continue
        frame = source_frame - first
        for key, (pos, role) in last.items():
            observed = current.get(key, False)
            rows.append(
                (
                    frame,
                    frame / fps,
                    0 if key is None else ids[key],
                    role,
                    *pos,
                    observed,
                    float(observed),
                )
            )
    # A clip-level direction can only represent one orientation across the window.
    from kloppy.domain import Orientation

    orientation = metadata.orientation
    directions = set()
    for record, t in zip(records, times):
        if not first <= round(t * fps) < stop:
            continue
        period = record.period.id
        if (
            orientation in (Orientation.STATIC_HOME_AWAY, Orientation.STATIC_AWAY_HOME)
            and period != 5
        ):
            directions.add(
                "right" if orientation == Orientation.STATIC_HOME_AWAY else "left"
            )
        elif orientation in (
            Orientation.HOME_AWAY,
            Orientation.AWAY_HOME,
        ) and period in (1, 2, 3, 4):
            right = (orientation == Orientation.HOME_AWAY) == (period % 2 == 1)
            directions.add("right" if right else "left")
        else:
            directions.add(None)
    home_attacks = next(iter(directions)) if len(directions) == 1 else None
    meta = MatchMeta(
        fps,
        TeamMeta(home.name if home else "Home", DEFAULT_TEAM_COLOURS["home"]),
        TeamMeta(away.name if away else "Away", DEFAULT_TEAM_COLOURS["away"]),
        f"Open tracking data via kloppy ({metadata.provider.value})",
        n_frames,
        [],
        length,
        width,
        home_attacks=home_attacks,
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))


def import_open_data(
    provider: str, match_id: str | int, start_s: float = 0.0, end_s: float | None = 60.0
) -> Clip:
    from kloppy import metrica, skillcorner
    from kloppy.config import config_context

    if provider not in ("metrica", "skillcorner"):
        raise ValueError("valid providers: metrica, skillcorner")
    frame_range(None, 1, start_s, end_s)
    key = sha256(
        f"{__version__}:importer-2:{provider}:{match_id}:{start_s}:{end_s}".encode()
    ).hexdigest()[:24]
    cache = cache_dir() / key
    if (cache / "match.json").exists():
        return load_clip(cache)
    # Load one extra frame because provider timestamps can start at 1/fps.
    rate = 25 if provider == "metrica" else 10
    _, stop = frame_range(None, rate, start_s, end_s)
    limit = stop + 1 if stop is not None else None
    loader = (
        metrica.load_open_data if provider == "metrica" else skillcorner.load_open_data
    )
    kwargs = {"include_empty_frames": True} if provider == "skillcorner" else {}
    # A match-specific raw cache lets visibility restoration find the downloaded
    # feed by its contents, without depending on kloppy's upstream URL layout.
    raw_cache = (
        cache_dir() / "raw" / provider / sha256(str(match_id).encode()).hexdigest()[:24]
    )
    with config_context("cache", str(raw_cache)):
        dataset = loader(match_id=match_id, limit=limit, **kwargs)
        if provider == "skillcorner":
            _restore_skillcorner_visibility(dataset, raw_cache)
    clip = clip_from_kloppy(dataset, start_s, end_s)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{key}.", dir=cache.parent) as temporary:
        staged = Path(temporary) / "clip"
        save_clip(clip, staged)
        # Only a complete pair of files is ever visible under the cache key.
        try:
            staged.rename(cache)
        except FileExistsError:
            # Another importer may have published the same immutable clip.
            load_clip(cache)
    return clip


def _restore_skillcorner_visibility(dataset, raw_cache: Path) -> None:
    """Restore dropped detection flags from kloppy's already downloaded JSONL."""
    remaining = {
        record.frame_id: record
        for record in dataset.records
        if any(
            data is not None and "is_detected" not in data.other_data
            for data in record.players_data.values()
        )
        or (
            record.ball_coordinates is not None
            and "ball_is_detected" not in record.other_data
        )
    }
    if not remaining:
        return
    for path in sorted(raw_cache.iterdir()) if raw_cache.exists() else []:
        if not path.is_file():
            continue
        with path.open("rb") as raw:
            try:
                first = json.loads(raw.readline())
            except (ValueError, UnicodeDecodeError):
                continue
            if (
                not isinstance(first, dict)
                or not {"frame", "player_data"} <= first.keys()
            ):
                continue
            raw.seek(0)
            for line in raw:
                if not line.strip():
                    continue
                item = json.loads(line)
                record = remaining.pop(item["frame"], None)
                if record is not None:
                    detected = {
                        str(p["player_id"]): p.get("is_detected") is True
                        for p in item.get("player_data", [])
                    }
                    for player, data in record.players_data.items():
                        if data is not None:
                            data.other_data.setdefault(
                                "is_detected", detected.get(player.player_id, False)
                            )
                    record.other_data.setdefault(
                        "ball_is_detected",
                        (item.get("ball_data") or {}).get("is_detected") is True,
                    )
                if not remaining:
                    return
    raise ValueError("SkillCorner visibility data does not cover imported frames")
