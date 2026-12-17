"""Strict geometric snapshots; no possession inference or coordinate rotation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.data.pipeline import DEFAULT_PROCESSED, publication_path
from src.data.preprocess import MAX_QC_SPEED_MPS


@dataclass
class MatchSnapshot:
    """One strict, unrotated SkillCorner geometric state with aligned identities.

    All player arrays share ascending provider player_id row order; roster shirt
    numbers are display labels and can repeat across teams. Selection requires
    eligible 11-v-11 geometry/participation, not live play, known possession, direct
    detection or exclusively on-pitch observations. Coordinates are native centred
    metres; velocities are metres/second. Provider extrapolations remain distinct.
    """
    match_id: int
    period: int
    frame: int
    pitch_length: float
    pitch_width: float
    fps: float
    home_team_id: int
    away_team_id: int
    home_attacking_direction: int | None  # +1/-1 native home direction; independent of chosen defending team.
    timestamp: str | None
    time_s: float | None  # Raw football clock in seconds, not model-relative integration time.
    player_ids: NDArray[np.int64]  # (N,) provider identities; row indices used by fragility are different.
    shirt_numbers: NDArray[np.object_]  # (N,), roster integers or None when unknown
    team_ids: NDArray[np.int64]  # (N,) team identities, same player order; no attack/defense inference.
    positions: NDArray[np.float64]  # (N,2) native metric x/y, aligned with all masks and IDs.
    velocities: NDArray[np.float64]  # (N,2) m/s; past-window estimates after stored precision promotion.
    ball_position: NDArray[np.float64]  # (2,) native metric x/y; same frame as player geometry.
    goalkeeper_mask: NDArray[np.bool_]  # (N,) roster role; include in baseline, exclude removal candidates.
    detected_mask: NDArray[np.bool_]  # (N,) directly detected observations.
    extrapolated_mask: NDArray[np.bool_]  # (N,) provider extrapolations, retained as model inputs.
    ball_is_detected: bool | None
    possession_team_id: int | None
    possession_player_id: int | None

    @property
    def unknown_detection_mask(self) -> NDArray[np.bool_]:
        return ~(self.detected_mask | self.extrapolated_mask)


def _require_published(path: Path):
    if not path.is_file():
        raise ValueError(f"Missing publication record: {path}; rerun preprocessing")
    marker = json.loads(path.read_text(encoding="utf-8"))
    if marker.get("status") != "success":
        raise ValueError(f"Incomplete publication: {path}; successful rerun required")


def _read(path: Path, predicate: pl.Expr):
    if not path.is_file():
        raise FileNotFoundError(path)
    return pl.scan_parquet(path).filter(predicate).collect()


def load_snapshot(
    match_id: int, period: int, frame: int, *, processed_dir: Path = DEFAULT_PROCESSED
) -> MatchSnapshot:
    """Load and revalidate one published strict 11-v-11 snapshot.

    Parameters
    ----------
    match_id, period, frame : int
        Original provider identifiers; supported periods 1/2 and raw frame number.
    processed_dir : pathlib.Path
        Existing published match-partitioned Parquet root. This function reads only.

    Returns
    -------
    MatchSnapshot
        Exactly 22 unique eligible players in ascending player_id order, aligned
        geometry/teams/keeper/provenance/shirt arrays, and one finite ball position.
        Native centred metric geometry, without coordinate rotation or team-role inference.

    Notes
    -----
    Rechecks publication markers, participation identity sets, role/roster joins,
    geometry and velocity QC. Missing/duplicate/ineligible states raise rather than
    silently dropping players. Stored Float32 velocity/ball values are promoted to
    Float64, not recovered at higher source precision. Eligibility does not identify
    live play or validate provider extrapolation accuracy; nullable possession stays
    nullable. For removal/critical identities use original array rows to index IDs.
    """
    if period not in (1, 2):
        raise ValueError(f"Unsupported period: {period}")
    root = Path(processed_dir)
    _require_published(root / "diagnostics/metadata_publication.json")
    _require_published(publication_path(root, match_id))
    match = _read(root / "matches.parquet", pl.col("match_id") == match_id)
    if match.height != 1:
        raise ValueError(f"Expected one metadata row for match {match_id}")
    meta = match.row(0, named=True)
    for name in ("pitch_length", "pitch_width", "fps"):
        if meta[name] is None or not np.isfinite(meta[name]) or meta[name] <= 0:
            raise ValueError(f"Invalid snapshot metadata: {name}")
    home, away = meta["home_team_id"], meta["away_team_id"]
    if home is None or away is None or home == away:
        raise ValueError("Invalid snapshot teams")
    direction = meta[f"home_direction_p{period}"]
    if direction not in (-1, 1):
        raise ValueError("Unknown attacking direction")
    selector = (
        (pl.col("match_id") == match_id)
        & (pl.col("period") == period)
        & (pl.col("frame") == frame)
    )
    frames = _read(root / "frames" / f"{match_id}.parquet", selector)
    if frames.height != 1:
        raise ValueError(
            f"Expected one frame for {(match_id, period, frame)}, found {frames.height}"
        )
    info = frames.row(0, named=True)
    if info["valid_snapshot"] is not True:
        reasons = {
            k: v
            for k, v in info.items()
            if k.startswith("n_") or k == "valid_ball_position"
        }
        raise ValueError(f"Ineligible snapshot {(match_id, period, frame)}: {reasons}")
    for label in ("home", "away"):
        if (
            info[f"n_expected_{label}_players"] != 11
            or info[f"n_valid_{label}_players"] != 11
        ):
            raise ValueError("Stored roster counts contradict primary eligibility")
    if any(
        info[c] != 0
        for c in (
            "n_unknown_roster_players",
            "n_inactive_tracked_players",
            "n_unknown_participation_tracked_players",
        )
    ):
        raise ValueError("Extraneous or unknown tracked observations")
    players = _read(root / "tracking" / f"{match_id}.parquet", selector).sort(
        "player_id"
    )
    if players.height != 22 or players["valid_player"].to_list() != [True] * 22:
        raise ValueError(
            "Primary snapshot must contain exactly 22 eligible observations"
        )
    if players["player_id"].null_count() or players["player_id"].n_unique() != 22:
        raise ValueError("Invalid/duplicate snapshot identities")
    if players["is_goalkeeper"].null_count() or players["team_id"].null_count():
        raise ValueError("Unknown role/team in primary snapshot")
    ids = players["player_id"].to_numpy().astype(np.int64)
    teams = players["team_id"].to_numpy().astype(np.int64)
    if (teams == home).sum() != 11 or (teams == away).sum() != 11:
        raise ValueError("Snapshot is not 11-v-11")
    for flag in ("valid_position", "valid_velocity", "is_active"):
        if players[flag].to_list() != [True] * 22:
            raise ValueError(f"Invalid snapshot flag: {flag}")
    part = _read(
        root / "participation.parquet",
        (pl.col("match_id") == match_id)
        & (pl.col("period") == period)
        & (pl.col("frame_start") < frame)
        & (pl.col("frame_end") > frame),
    )
    if part.height != 22 or set(part["player_id"]) != set(ids.tolist()):
        raise ValueError("Expected and observed active identity sets disagree")
    roster = _read(root / "players.parquet", pl.col("match_id") == match_id)
    matched = players.select("player_id", "team_id", "is_goalkeeper").join(
        roster.select("player_id", "team_id", "is_goalkeeper", "shirt_number"),
        on="player_id",
        how="left",
        validate="1:1",
        suffix="_roster",
    ).sort("player_id")
    if matched.filter(
        pl.col("team_id_roster").is_null()
        | pl.col("is_goalkeeper_roster").is_null()
        | (pl.col("team_id") != pl.col("team_id_roster"))
        | (pl.col("is_goalkeeper") != pl.col("is_goalkeeper_roster"))
    ).height:
        raise ValueError("Snapshot attributes disagree with roster")
    positions = players.select("x", "y").to_numpy().astype(np.float64)
    velocities = players.select("vx", "vy").to_numpy().astype(np.float64)
    ball = np.array([info["ball_x"], info["ball_y"]], dtype=np.float64)
    if not all(np.isfinite(arr).all() for arr in (positions, velocities, ball)):
        raise ValueError("Nonfinite snapshot geometry")
    if (np.linalg.norm(velocities, axis=1) > MAX_QC_SPEED_MPS + 1e-5).any():
        raise ValueError("Snapshot velocities exceed QC limit")
    if info["possession_team_id"] not in (None, home, away):
        raise ValueError("Unknown possession team")
    return MatchSnapshot(
        match_id=match_id,
        period=period,
        frame=frame,
        pitch_length=float(meta["pitch_length"]),
        pitch_width=float(meta["pitch_width"]),
        fps=float(meta["fps"]),
        home_team_id=home,
        away_team_id=away,
        home_attacking_direction=direction,
        timestamp=info["timestamp"],
        time_s=info["time_s"],
        player_ids=ids,
        shirt_numbers=np.array(matched["shirt_number"].to_list(), dtype=object),
        team_ids=teams,
        positions=positions,
        velocities=velocities,
        ball_position=ball,
        goalkeeper_mask=players["is_goalkeeper"].to_numpy().astype(bool),
        detected_mask=players["is_detected"].fill_null(False).to_numpy().astype(bool),
        extrapolated_mask=(players["is_detected"] == False)
        .fill_null(False)
        .to_numpy()
        .astype(bool),
        ball_is_detected=info["ball_is_detected"],
        possession_team_id=info["possession_team_id"],
        possession_player_id=info["possession_player_id"],
    )
