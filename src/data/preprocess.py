"""Native SkillCorner metadata/tracking transformations and measurement QC.

Raw IDs, frames, clocks, coordinates and observation provenance are retained.
This module does not define attacking/defending tactical roles, infer live play,
or normalize direction. Numerical models consume downstream aligned snapshots.
"""
import json
from io import BytesIO
from pathlib import Path

import polars as pl
from numpy import float64

from src.data import schemas
from src.data.participation import activity_tables, extract_participation

ROOT = Path(__file__).resolve().parents[2]
DATASET_FPS = 10.0
VELOCITY_WINDOW = 6
MAX_QC_SPEED_MPS = 12.0

pl.Config.set_tbl_rows(50)
pl.Config.set_tbl_cols(20)


def process_metadata(match_id: int, *, raw_dir: Path = ROOT / "data/raw", source=None):
    """Read native match/roster metadata and preserve participation endpoints.

    Parameters
    ----------
    match_id : int
        Inventory provider match identifier.
    raw_dir : pathlib.Path
        Existing raw data root; metadata remains the source of truth.
    source : MemoryMatch, optional
        Already acquired source bytes. Uses the identical metadata rules and
        reports file availability from this bundle, without invented local paths.

    Returns
    -------
    tuple of polars.DataFrame
        Match metadata, complete match roster, original participation sequences.
        Actual pitch dimensions/directions and IDs are retained; fps uses DATASET_FPS.

    Notes
    -----
    No team-role or frame-level possession/live-play inference. Missing sequence
    data is not converted from coarse period summaries into invented intervals.
    This is an in-memory transformation; persistence is handled separately.
    """
    match_dir = Path(raw_dir) / str(match_id)
    if source is None:
        with open(match_dir / f"{match_id}_match.json", "r", encoding="utf-8") as file:
            meta = json.load(file)
    else:
        if source.match_id != match_id:
            raise ValueError("Source bundle/match ID mismatch")
        meta = json.loads(source.read("match.json"))

    if meta["id"] != match_id or isinstance(meta["id"], bool):
        raise ValueError(f"Metadata/inventory match ID mismatch: {match_id}")
    if meta["home_team"]["id"] == meta["away_team"]["id"]:
        raise ValueError("Home/away teams must differ")
    for value in (meta["id"], meta["home_team"]["id"], meta["away_team"]["id"]):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("Metadata identifiers must be integers")
    directions = {"left_to_right": 1, "right_to_left": -1}
    if len(meta["home_team_side"]) < 2 or any(
        side not in directions for side in meta["home_team_side"][:2]
    ):
        raise ValueError("Unsupported home_team_side values")
    for name in ("pitch_length", "pitch_width"):
        if not 0 < float(meta[name]) < float("inf"):
            raise ValueError(f"Invalid {name}")

    match_meta = {
        "match_id": meta["id"],
        "home_team_id": meta["home_team"]["id"],
        "away_team_id": meta["away_team"]["id"],
        "home_team_name": meta["home_team"]["name"],
        "away_team_name": meta["away_team"]["name"],
        "pitch_length": float64(meta["pitch_length"]),
        "pitch_width": float64(meta["pitch_width"]),
        "home_direction_p1": directions[meta["home_team_side"][0]],
        "home_direction_p2": directions[meta["home_team_side"][1]],
        "fps": DATASET_FPS,
        "has_tracking": source.contains("tracking_extrapolated.jsonl") if source is not None else (
            match_dir / f"{match_id}_tracking_extrapolated.jsonl"
        ).is_file(),
        "has_dynamic_events": source.contains("dynamic_events.csv") if source is not None else (match_dir / f"{match_id}_dynamic_events.csv").is_file(),
        "has_phases": source.contains("phases_of_play.csv") if source is not None else (match_dir / f"{match_id}_phases_of_play.csv").is_file(),
    }

    player_meta = []
    for player in meta["players"]:
        if not isinstance(player["id"], int) or isinstance(player["id"], bool):
            raise ValueError("Roster identifiers must be integers")
        if (
            not isinstance(player["player_role"]["name"], str)
            or not player["player_role"]["name"]
        ):
            raise ValueError("Missing roster role")
        if player["team_id"] not in (
            match_meta["home_team_id"],
            match_meta["away_team_id"],
        ):
            raise ValueError(f"Unknown roster team for player {player['id']}")
        playing = player.get("playing_time") or {}
        known_unused = (
            player["start_time"] is None
            and player["end_time"] is None
            and not playing.get("total")
            and not playing.get("by_period")
            and not playing.get("sequences")
        )
        temp = {
            "match_id": meta["id"],
            "player_id": player["id"],
            "player_fullname": f"{player['first_name'].strip()} {player['last_name'].strip()}",
            "player_shortname": player["short_name"],
            "team_id": player["team_id"],
            "is_home": meta["home_team"]["id"] == player["team_id"],
            "shirt_number": player["number"],
            "position": player["player_role"]["name"],
            "is_goalkeeper": player["player_role"]["name"] == "Goalkeeper",
            "start_time": player["start_time"],
            "end_time": player["end_time"],
            "participation_known": bool(playing.get("sequences")) or known_unused,
        }
        player_meta.append(temp)

    match_table = pl.DataFrame(match_meta)
    players = pl.DataFrame(player_meta)
    players = (
        players.with_columns(
            clock_to_seconds("start_time").alias("start_time_s"),
            clock_to_seconds("end_time").alias("end_time_s"),
        )
        .with_columns(
            pl.col("start_time_s").is_not_null().alias("did_play"),
            (pl.col("start_time_s") == 0).fill_null(False).alias("is_starter"),
            (
                pl.col("start_time_s").is_not_null() & pl.col("end_time_s").is_null()
            ).alias("played_until_end"),
        )
        .drop("start_time", "end_time")
    )

    # print(players)
    # print(match_table)
    # Unused substitutes cannot have an end time.
    if not players.filter(
        pl.col("start_time_s").is_null() & pl.col("end_time_s").is_not_null()
    ).is_empty():
        raise ValueError("Exit clock without entry clock")
    # Exit time cannot precede entry time,
    # assuming a comparable game-clock convention.
    if not players.filter(pl.col("end_time_s") < pl.col("start_time_s")).is_empty():
        raise ValueError("Exit clock precedes entry clock")
    # Starters must have participated.
    if not players.filter(pl.col("is_starter") & ~pl.col("did_play")).is_empty():
        raise ValueError("Starter did not participate")

    match_table = schemas.conform(match_table, schemas.MATCHES)
    players = schemas.conform(players, schemas.PLAYERS).sort("match_id", "player_id")
    schemas.unique_keys(players, ["match_id", "player_id"])
    participation = extract_participation(meta)
    return match_table, players, participation


def _tracking_diagnostics(tracking_table: pl.DataFrame) -> pl.DataFrame:
    """Compact summary counts and speed quantiles for optional diagnostics."""
    return tracking_table.select(
        pl.len().alias("n_rows"),
        pl.col("speed").is_null().sum().alias("n_null_speed"),
        pl.col("has_frame_gap").sum().alias("n_frame_gaps"),
        pl.col("implausible_raw_jump").sum().alias("n_implausible_raw_jumps"),
        pl.col("implausible_smoothed_speed")
        .sum()
        .alias("n_implausible_smoothed_speeds"),
        pl.col("raw_step_speed").quantile(0.50).alias("raw_speed_p50"),
        pl.col("raw_step_speed").quantile(0.95).alias("raw_speed_p95"),
        pl.col("raw_step_speed").quantile(0.99).alias("raw_speed_p99"),
        pl.col("raw_step_speed").max().alias("raw_speed_max"),
        pl.col("speed").quantile(0.50).alias("smoothed_speed_p50"),
        pl.col("speed").quantile(0.95).alias("smoothed_speed_p95"),
        pl.col("speed").quantile(0.99).alias("smoothed_speed_p99"),
        pl.col("speed").max().alias("smoothed_speed_max"),
    )


def process_tracking(
    match_id,
    player_df,
    participation_df,
    match_metadata,
    *,
    diagnostics: bool = False,
    raw_dir: Path = ROOT / "data/raw",
    source=None,
):
    """Build one match frame/tracking tables with conservative past-only velocity QC.

    Parameters
    ----------
    match_id : int
        Original provider match identifier.
    player_df, participation_df, match_metadata : polars.DataFrame
        Aligned metadata tables from process_metadata, including independent
        participation sequences, team identities, pitch dimensions and dataset fps.
    diagnostics : bool
        Include existing optional diagnostic output; does not redefine eligibility.
    raw_dir : pathlib.Path
        Existing raw JSONL root, processed one match at a time.
    source : MemoryMatch, optional
        Already acquired JSONL bytes. Identical parsing, QC and output schemas;
        no raw file is written and local path behavior is unchanged when omitted.

    Returns
    -------
    tuple of polars.DataFrame
        Frames and player tracking at original 10 Hz, physical schemas enforced.
        Native x/y, raw clocks/frame IDs and detected/extrapolated/unknown provenance
        remain distinguishable. Fitted velocities are stored Float32, missing if invalid.

    Notes
    -----
    Six-observation trailing OLS spans .5 s on clean 10 Hz segments. Segments
    reset at periods, gaps, invalid observations, raw jumps and participation changes;
    no future observations, interpolation or zero-filling are introduced here.
    Provider extrapolation may itself be offline, so past-only OLS is not proof of
    prospective source availability. Strict valid_snapshot means complete eligible
    geometry/participation, not live play, pressing or known possession. No coordinate
    normalization is stored and finite off-pitch/extrapolated observations are retained.
    """
    match_dir = Path(raw_dir) / str(match_id)

    match_players = player_df.filter(pl.col("match_id") == match_id)

    if match_players.select("player_id").is_duplicated().any():
        raise ValueError(
            f"Duplicate (match_id, player_id) rows in player_df for match {match_id}"
        )

    home_teams = match_players.filter(pl.col("is_home"))["team_id"].unique().to_list()
    away_teams = match_players.filter(~pl.col("is_home"))["team_id"].unique().to_list()
    if len(home_teams) != 1 or len(away_teams) != 1:
        raise ValueError(
            f"Expected 1 home and 1 away team_id for match {match_id}, got {home_teams}, {away_teams}"
        )

    home_team_id, away_team_id = home_teams[0], away_teams[0]
    home_ids = match_players.filter(pl.col("is_home"))["player_id"].to_list()
    away_ids = match_players.filter(~pl.col("is_home"))["player_id"].to_list()
    known_ids = home_ids + away_ids

    # Some releases begin with thousands of null/empty audit frames. Infer across
    # the file rather than freezing the first 100 records' Null dtypes. This is
    # one DataFrame materialization; schema inference may perform an extra pass.
    if source is not None and source.match_id != match_id:
        raise ValueError("Source bundle/match ID mismatch")
    tracking_input = (match_dir / f"{match_id}_tracking_extrapolated.jsonl" if source is None
                      else BytesIO(source.read("tracking_extrapolated.jsonl")))
    tracking = pl.read_ndjson(tracking_input, infer_schema_length=None)
    tracking = _normalize_raw(tracking)

    p_id = pl.element().struct.field("player_id")
    p_det = pl.element().struct.field("is_detected")

    frame_metadata = (
        tracking.with_columns(
            pl.col("possession")
            .struct.field("player_id")
            .alias("possession_player_id"),
            pl.col("possession").struct.field("group").alias("possession_group"),
        )
        .join(
            match_players.select(
                pl.col("player_id").alias("possession_player_id"),
                pl.col("team_id").alias("_player_possession_team_id"),
            ),
            on="possession_player_id",
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.when(pl.col("possession_group") == "home team")
            .then(pl.lit(home_team_id, dtype=pl.Int64))
            .when(pl.col("possession_group") == "away team")
            .then(pl.lit(away_team_id, dtype=pl.Int64))
            .otherwise(None)
            .alias("_group_possession_team_id")
        )
    )

    n_conflicts = frame_metadata.select(
        (
            pl.col("_player_possession_team_id").is_not_null()
            & pl.col("_group_possession_team_id").is_not_null()
            & (
                pl.col("_player_possession_team_id")
                != pl.col("_group_possession_team_id")
            )
        ).sum()
    ).item()
    if n_conflicts > 0:
        raise ValueError(
            f"Found {n_conflicts} frames where possession_player_id team conflicts with possession_group"
        )

    frame_metadata = frame_metadata.select(
        pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
        pl.col("frame").cast(pl.Int64),
        pl.col("period").cast(pl.Int8),
        pl.col("timestamp"),
        clock_to_seconds("timestamp").cast(pl.Float64).alias("time_s"),
        pl.col("ball_data").struct.field("x").cast(pl.Float32).alias("ball_x"),
        pl.col("ball_data").struct.field("y").cast(pl.Float32).alias("ball_y"),
        pl.col("ball_data").struct.field("z").cast(pl.Float32).alias("ball_z"),
        pl.col("ball_data").struct.field("is_detected").alias("ball_is_detected"),
        pl.col("possession_player_id"),
        pl.col("possession_group"),
        pl.coalesce("_player_possession_team_id", "_group_possession_team_id")
        .cast(pl.Int64)
        .alias("possession_team_id"),
        # Raw roster-based counts
        pl.col("player_data")
        .list.eval(p_id.is_in(home_ids).sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_raw_home_players"),
        pl.col("player_data")
        .list.eval(p_id.is_in(away_ids).sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_raw_away_players"),
        pl.col("player_data")
        .list.eval((p_id.is_null() | ~p_id.is_in(known_ids)).sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_unknown_roster_players"),
        # Detection provenance counts (detected + extrapolated + unknown == total entries)
        pl.col("player_data")
        .list.eval(p_det.sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_detected_players"),
        pl.col("player_data")
        .list.eval((~p_det).sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_extrapolated_players"),
        pl.col("player_data")
        .list.eval(p_det.is_null().sum())
        .list.first()
        .cast(pl.Int32)
        .alias("n_unknown_detection_players"),
    )

    schemas.unique_keys(frame_metadata, ["match_id", "frame"])
    membership, expected, boundaries = activity_tables(
        frame_metadata, match_players, participation_df, home_team_id, away_team_id
    )

    # --- Player-frame tracking table & trailing OLS velocity ---
    W = VELOCITY_WINDOW
    DT = 1.0 / match_metadata["fps"][0]
    MAX_SPEED = MAX_QC_SPEED_MPS

    tracking_table = (
        tracking.select("frame", "period", "player_data")
        .filter(pl.col("player_data").list.len() > 0)
        .explode("player_data")
        .unnest("player_data")
        .join(
            match_players.select(
                "player_id", "is_goalkeeper", "team_id", "participation_known"
            ),
            on="player_id",
            how="left",
            validate="m:1",
        )
        .with_columns(pl.lit(match_id, dtype=pl.Int64).alias("match_id"))
        .with_row_index("_row_id")
        .join(
            membership.select(
                "match_id", "frame", "player_id", "participation_sequence_id"
            ),
            on=["match_id", "frame", "player_id"],
            how="left",
            validate="m:1",
        )
        .join(
            boundaries,
            on=["match_id", "frame", "player_id"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.col("participation_sequence_id").is_not_null().alias("is_active"),
            (pl.col("x").is_finite() & pl.col("y").is_finite())
            .fill_null(False)
            .alias("valid_position"),
            pl.lit(False).alias("is_interpolated"),
        )
        .with_columns(
            pl.when(pl.col("is_active"))
            .then(pl.lit("active"))
            .when(
                pl.col("participation_known").fill_null(False)
                & pl.col("period").is_in([1, 2]).fill_null(False)
                & ~pl.col("_boundary").fill_null(False)
            )
            .then(pl.lit("inactive"))
            .otherwise(pl.lit("unknown"))
            .alias("participation_status"),
            pl.when(pl.col("valid_position"))
            .then(
                (pl.col("x").abs() > match_metadata["pitch_length"][0] / 2)
                | (pl.col("y").abs() > match_metadata["pitch_width"][0] / 2)
            )
            .otherwise(None)
            .alias("outside_pitch"),
            (
                pl.col("is_active")
                & pl.col("valid_position")
                & pl.col("player_id").is_not_null()
            ).alias("_clean"),
        )
    )

    key_cols = ["match_id", "period", "frame", "player_id"]
    identified = tracking_table.filter(pl.col("player_id").is_not_null())
    if identified.select(key_cols).is_duplicated().any():
        dup_summary = (
            identified.group_by(key_cols)
            .len()
            .filter(pl.col("len") > 1)
            .sort("len", descending=True)
        )
        raise ValueError(
            f"Found {dup_summary.height} duplicate {tuple(key_cols)} keys "
            f"in match {match_id}. Sample: {dup_summary.head(5).to_dicts()}"
        )

    group = ["period", "player_id", "_anonymous_id"]

    def rsum(expr: pl.Expr) -> pl.Expr:
        return expr.rolling_sum(window_size=W).over(*group, "_seg_id")

    t = pl.col("_t")
    x = pl.when(pl.col("_clean")).then(pl.col("x")).cast(pl.Float64)
    y = pl.when(pl.col("_clean")).then(pl.col("y")).cast(pl.Float64)

    # All rolling sums share the same past-only player/period/segment window;
    # missing one coordinate invalidates the common two-dimensional velocity history.
    sum_t = rsum(t)
    sum_t2 = rsum(t.pow(2))
    # OLS slope denominator; unavailable warm-up histories remain missing, not stationary.
    denom = W * sum_t2 - sum_t.pow(2)

    tracking_table = (
        tracking_table.with_columns(
            pl.when(pl.col("player_id").is_null())
            .then(pl.col("_row_id") + 1)
            .otherwise(0)
            .alias("_anonymous_id")
        )
        .sort("period", "player_id", "frame", "_row_id")
        .with_columns(
            pl.col("frame").diff().over(group).alias("_frame_diff"),
            x.diff().over(group).alias("_dx"),
            y.diff().over(group).alias("_dy"),
            (
                pl.col("_clean")
                & pl.col("_clean").shift().over(group)
                & (
                    pl.col("participation_sequence_id")
                    == pl.col("participation_sequence_id").shift().over(group)
                )
            )
            .fill_null(False)
            .alias("_continuous"),
        )
        .with_columns(
            (pl.col("_frame_diff") > 1).fill_null(False).alias("has_frame_gap"),
            pl.when((pl.col("_frame_diff") == 1) & pl.col("_continuous"))
            .then((pl.col("_dx").pow(2) + pl.col("_dy").pow(2)).sqrt() / DT)
            .cast(pl.Float32)
            .alias("raw_step_speed"),
        )
        .with_columns(
            (pl.col("raw_step_speed") > MAX_SPEED).alias("implausible_raw_jump"),
        )
        .with_columns(
            ((pl.col("frame") - pl.col("frame").min().over("period")) * DT)
            .cast(pl.Float64)
            .alias("_t"),
            # Break segment on any non-consecutive frame or rejected raw jump
            (
                pl.col("_frame_diff").ne(1).fill_null(True)
                | pl.col("implausible_raw_jump").fill_null(False)
                | ~pl.col("_continuous")
            )
            .cum_sum()
            .over(group)
            .alias("_seg_id"),
        )
        .with_columns(
            pl.when(denom > 0)
            .then((W * rsum(t * x) - sum_t * rsum(x)) / denom)
            .cast(pl.Float32)
            .alias("vx"),
            pl.when(denom > 0)
            .then((W * rsum(t * y) - sum_t * rsum(y)) / denom)
            .cast(pl.Float32)
            .alias("vy"),
        )
        .with_columns(
            [
                pl.when(pl.col("vx").is_finite() & pl.col("vy").is_finite())
                .then(pl.col(axis))
                .otherwise(None)
                .alias(axis)
                for axis in ("vx", "vy")
            ]
        )
        .with_columns(
            (pl.col("vx").pow(2) + pl.col("vy").pow(2))
            .sqrt()
            .cast(pl.Float32)
            .alias("speed")
        )
        .with_columns((pl.col("speed") > MAX_SPEED).alias("implausible_smoothed_speed"))
        .with_columns(
            (
                pl.col("_clean")
                & pl.col("vx").is_finite()
                & pl.col("vy").is_finite()
                & pl.col("speed").is_finite()
                & (pl.col("speed") <= MAX_SPEED)
            )
            .fill_null(False)
            .alias("valid_velocity")
        )
        .with_columns(
            (
                pl.col("valid_velocity")
                & pl.col("valid_position")
                & pl.col("is_active")
                & pl.col("team_id").is_in([home_team_id, away_team_id])
                & pl.col("period").is_in([1, 2])
                & pl.col("player_id").is_not_null()
                & pl.col("is_goalkeeper").is_not_null()
            )
            .fill_null(False)
            .alias("valid_player")
        )
    )
    tracking_table = schemas.conform(tracking_table, schemas.TRACKING)
    frame_metadata = _frame_quality(
        frame_metadata, tracking_table, expected, home_team_id, away_team_id
    )
    if tracking_table.height != tracking["player_data"].list.len().sum():
        raise ValueError("Raw player row count did not reconcile")
    if frame_metadata.height != tracking.height:
        raise ValueError("Raw frame row count did not reconcile")

    if diagnostics:
        print(_tracking_diagnostics(tracking_table))

    return frame_metadata, tracking_table


def _normalize_raw(raw: pl.DataFrame) -> pl.DataFrame:
    """Validate required native fields and supply typed null optional fields."""
    required = {
        "frame",
        "period",
        "timestamp",
        "ball_data",
        "player_data",
        "possession",
    }
    if required - set(raw.columns):
        raise ValueError(f"Missing raw fields: {sorted(required - set(raw.columns))}")
    if raw.is_empty() or raw["player_data"].null_count():
        raise ValueError(
            "Empty input or unknown player array; expected an explicit list"
        )

    def noninteger(expr):
        numeric = expr.cast(pl.Float64, strict=True)
        return (
            numeric.is_not_null()
            & (~numeric.is_finite() | (numeric != numeric.floor()))
        ).fill_null(False)

    for col in ("frame", "period"):
        if raw.select(noninteger(pl.col(col)).any()).item():
            raise ValueError(f"Noninteger raw {col}")
    specs = {
        "ball_data": (
            {
                "x": pl.Float64,
                "y": pl.Float64,
                "z": pl.Float64,
                "is_detected": pl.Boolean,
            },
            {"x", "y"},
        ),
        "possession": (
            {"player_id": pl.Int64, "group": pl.String},
            {"player_id", "group"},
        ),
    }
    for col, (fields, required_fields) in specs.items():
        dtype = raw.schema[col]
        names = set(dtype.to_schema()) if isinstance(dtype, pl.Struct) else set()
        if required_fields - names:
            raise ValueError(
                f"Missing required {col} fields: {required_fields - names}"
            )
        if (
            col == "possession"
            and raw.select(
                noninteger(pl.col(col).struct.field("player_id")).any()
            ).item()
        ):
            raise ValueError("Noninteger possession player ID")
        raw = raw.with_columns(
            pl.struct(
                [
                    (pl.col(col).struct.field(name) if name in names else pl.lit(None))
                    .cast(typ)
                    .alias(name)
                    for name, typ in fields.items()
                ]
            ).alias(col)
        )
    dtype = raw.schema["player_data"]
    inner = dtype.inner if isinstance(dtype, pl.List) else None
    if not isinstance(inner, pl.Struct):
        if raw["player_data"].list.len().sum() != 0:
            raise ValueError("player_data must contain player structs")
        raw = raw.with_columns(
            pl.col("player_data").cast(
                pl.List(
                    pl.Struct(
                        {
                            "player_id": pl.Int64,
                            "x": pl.Float64,
                            "y": pl.Float64,
                            "is_detected": pl.Boolean,
                        }
                    )
                )
            )
        )
    else:
        names = set(inner.to_schema())
        if {"player_id", "x", "y"} - names:
            raise ValueError("Missing required player fields")
        if raw.select(
            pl.col("player_data")
            .list.eval(noninteger(pl.element().struct.field("player_id")))
            .list.any()
            .any()
        ).item():
            raise ValueError("Noninteger tracking player ID")
        raw = raw.with_columns(
            pl.col("player_data").list.eval(
                pl.struct(
                    [
                        (
                            pl.element().struct.field(name)
                            if name in names
                            else pl.lit(None)
                        )
                        .cast(typ)
                        .alias(name)
                        for name, typ in {
                            "player_id": pl.Int64,
                            "x": pl.Float64,
                            "y": pl.Float64,
                            "is_detected": pl.Boolean,
                        }.items()
                    ]
                )
            )
        )
    return raw.with_columns(
        pl.col("frame").cast(pl.Int64),
        pl.col("period").cast(pl.Int8),
        pl.col("timestamp").cast(pl.String),
    )


def _frame_quality(frames, tracking, expected, home_id, away_id):
    aggregations = []
    for label, team in (("home", home_id), ("away", away_id)):
        eligible = pl.col("valid_player") & (pl.col("team_id") == team)
        for prefix, extra in (
            ("n_valid", pl.lit(True)),
            ("n_detected_valid", pl.col("is_detected") == True),
            ("n_extrapolated_valid", pl.col("is_detected") == False),
            ("n_unknown_detection_valid", pl.col("is_detected").is_null()),
        ):
            aggregations.append(
                pl.col("player_id")
                .filter(eligible & extra)
                .n_unique()
                .cast(pl.Int32)
                .alias(f"{prefix}_{label}_players")
            )
    aggregations.extend(
        [
            (
                (pl.col("participation_status") == "inactive")
                & pl.col("team_id").is_not_null()
            )
            .sum()
            .cast(pl.Int32)
            .alias("n_inactive_tracked_players"),
            (
                (pl.col("participation_status") == "unknown")
                & pl.col("team_id").is_not_null()
            )
            .sum()
            .cast(pl.Int32)
            .alias("n_unknown_participation_tracked_players"),
        ]
    )
    counts = tracking.group_by("match_id", "frame").agg(aggregations)
    frames = frames.join(
        expected, on=["match_id", "frame"], how="left", validate="1:1"
    ).join(counts, on=["match_id", "frame"], how="left", validate="1:1")
    frames = (
        frames.with_columns(
            [pl.col(expr.meta.output_name()).fill_null(0) for expr in aggregations]
        )
        .with_columns(
            (pl.col("ball_x").is_finite() & pl.col("ball_y").is_finite())
            .fill_null(False)
            .alias("valid_ball_position"),
            pl.lit(None, dtype=pl.Boolean).alias("in_play"),
            *[
                pl.when(pl.col(f"n_valid_{label}_players") > 0)
                .then(
                    pl.col(f"n_detected_valid_{label}_players")
                    / pl.col(f"n_valid_{label}_players")
                )
                .otherwise(None)
                .alias(f"{label}_detection_fraction")
                for label in ("home", "away")
            ],
        )
        .with_columns(
            (
                pl.col("period").is_in([1, 2])
                & pl.col("valid_ball_position")
                & (pl.col("n_expected_home_players") == 11)
                & (pl.col("n_expected_away_players") == 11)
                & (pl.col("n_valid_home_players") == 11)
                & (pl.col("n_valid_away_players") == 11)
                & (pl.col("n_unknown_roster_players") == 0)
                & (pl.col("n_inactive_tracked_players") == 0)
                & (pl.col("n_unknown_participation_tracked_players") == 0)
            )
            .fill_null(False)
            .alias("valid_snapshot")
        )
    )
    return schemas.conform(frames, schemas.FRAMES).sort("frame")


def clock_to_seconds(column: str) -> pl.Expr:
    parts = pl.col(column).cast(pl.String).str.split_exact(":", 2)

    return (
        parts.struct.field("field_0").cast(pl.Int32) * 3600
        + parts.struct.field("field_1").cast(pl.Int32) * 60
        + parts.struct.field("field_2").cast(pl.Float64)
    )


if __name__ == "__main__":
    from src.data.pipeline import main

    raise SystemExit(main())
