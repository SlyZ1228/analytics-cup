import json
from pathlib import Path

import polars as pl
from numpy import float64

pl.Config.set_tbl_rows(50)
pl.Config.set_tbl_cols(20)


def process_metadata(match_id):
    match_dir = Path(__file__).resolve().parents[2] / f"data/raw/{match_id}"
    with open(match_dir / f"{match_id}_match.json", "r", encoding="utf-8") as file:
        meta = json.load(file)

    match_meta = {
        "match_id": meta["id"],
        "home_team_id": meta["home_team"]["id"],
        "away_team_id": meta["away_team"]["id"],
        "home_team_name": meta["home_team"]["name"],
        "away_team_name": meta["away_team"]["name"],
        "pitch_length": float64(meta["pitch_length"]),
        "pitch_width": float64(meta["pitch_width"]),
        "home_direction_p1": 1 if meta["home_team_side"][0] == "left_to_right" else -1,
        "home_direction_p2": 1 if meta["home_team_side"][1] == "left_to_right" else -1,
        "fps": 10,
        "has_tracking": (
            match_dir / f"{match_id}_tracking_extrapolated.jsonl"
        ).is_file(),
        "has_dynamic_events": (match_dir / f"{match_id}_dynamic_events.csv").is_file(),
        "has_phases": (match_dir / f"{match_id}_phases_of_play.csv").is_file(),
    }

    player_meta = []
    for player in meta["players"]:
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
    assert players.filter(
        pl.col("start_time_s").is_null() & pl.col("end_time_s").is_not_null()
    ).is_empty()
    # Exit time cannot precede entry time,
    # assuming a comparable game-clock convention.
    assert players.filter(pl.col("end_time_s") < pl.col("start_time_s")).is_empty()
    # Starters must have participated.
    assert players.filter(pl.col("is_starter") & ~pl.col("did_play")).is_empty()

    return match_table, players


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


def process_tracking(match_id, player_df, *, diagnostics: bool = False):
    match_dir = Path(__file__).resolve().parents[2] / f"data/raw/{match_id}"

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

    tracking = pl.read_ndjson(match_dir / f"{match_id}_tracking_extrapolated.jsonl")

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
        .cast(pl.Int8)
        .alias("n_raw_home_players"),
        pl.col("player_data")
        .list.eval(p_id.is_in(away_ids).sum())
        .list.first()
        .cast(pl.Int8)
        .alias("n_raw_away_players"),
        pl.col("player_data")
        .list.eval((p_id.is_null() | ~p_id.is_in(known_ids)).sum())
        .list.first()
        .cast(pl.Int8)
        .alias("n_unknown_roster_players"),
        # Detection provenance counts (detected + extrapolated + unknown == total entries)
        pl.col("player_data")
        .list.eval(p_det.sum())
        .list.first()
        .cast(pl.Int8)
        .alias("n_detected_players"),
        pl.col("player_data")
        .list.eval((~p_det).sum())
        .list.first()
        .cast(pl.Int8)
        .alias("n_extrapolated_players"),
        pl.col("player_data")
        .list.eval(p_det.is_null().sum())
        .list.first()
        .cast(pl.Int8)
        .alias("n_unknown_detection_players"),
    )

    assert frame_metadata.height == tracking.height, (
        f"Row count mismatch: {frame_metadata.height} != {tracking.height}"
    )
    assert not frame_metadata.select("frame").is_duplicated().any(), (
        f"Duplicate frames detected in match {match_id}"
    )

    # --- Player-frame tracking table & trailing OLS velocity ---
    W = 6  # 6 consecutive observations (0.5 s at 10 Hz)
    DT = 0.1  # 10 Hz -> 0.1 s per frame
    MAX_SPEED = 12.0  # m/s

    tracking_table = (
        tracking.select("frame", "period", "player_data")
        .filter(pl.col("player_data").list.len() > 0)
        .explode("player_data")
        .unnest("player_data")
        .join(
            match_players.select("player_id", "is_goalkeeper", "team_id"),
            on="player_id",
            how="left",
            validate="m:1",
        )
        .with_columns(pl.lit(match_id, dtype=pl.Int64).alias("match_id"))
    )

    key_cols = ["match_id", "period", "frame", "player_id"]
    if tracking_table.select(key_cols).is_duplicated().any():
        dup_summary = (
            tracking_table.group_by(key_cols)
            .len()
            .filter(pl.col("len") > 1)
            .sort("len", descending=True)
        )
        raise ValueError(
            f"Found {dup_summary.height} duplicate {tuple(key_cols)} keys "
            f"in match {match_id}. Sample: {dup_summary.head(5).to_dicts()}"
        )

    def rsum(expr: pl.Expr) -> pl.Expr:
        return expr.rolling_sum(window_size=W).over("period", "player_id", "_seg_id")

    t = pl.col("_t")
    x = pl.col("x").cast(pl.Float64)
    y = pl.col("y").cast(pl.Float64)

    sum_t = rsum(t)
    sum_t2 = rsum(t.pow(2))
    denom = W * sum_t2 - sum_t.pow(2)

    tracking_table = (
        tracking_table.sort("period", "player_id", "frame")
        .with_columns(
            pl.col("frame").diff().over("period", "player_id").alias("_frame_diff"),
            x.diff().over("period", "player_id").alias("_dx"),
            y.diff().over("period", "player_id").alias("_dy"),
        )
        .with_columns(
            (pl.col("_frame_diff") > 1).fill_null(False).alias("has_frame_gap"),
            pl.when(pl.col("_frame_diff") == 1)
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
            )
            .cum_sum()
            .over("period", "player_id")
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
            (pl.col("vx").pow(2) + pl.col("vy").pow(2))
            .sqrt()
            .cast(pl.Float32)
            .alias("speed")
        )
        .with_columns((pl.col("speed") > MAX_SPEED).alias("implausible_smoothed_speed"))
        .drop("_frame_diff", "_dx", "_dy", "_t", "_seg_id")
    )

    if diagnostics:
        print(_tracking_diagnostics(tracking_table))

    return frame_metadata, tracking_table


def clock_to_seconds(column: str) -> pl.Expr:
    parts = pl.col(column).str.split_exact(":", 2)

    return (
        parts.struct.field("field_0").cast(pl.Int32) * 3600
        + parts.struct.field("field_1").cast(pl.Int32) * 60
        + parts.struct.field("field_2").cast(pl.Float64)
    )


if __name__ == "__main__":
    meta, players = process_metadata(1874553)
    # print(players)
    frames, tracking = process_tracking(1874553, players, diagnostics=True)
    print(tracking)
    # match_ids = [d.name for d in Path("/data/raw").iterdir() if d.is_dir()]
    # match_tables = []
    # player_tables = []
    #
    # for match_id in match_ids:
    #     # Process metadata
    #     match_dict, player_dicts = process_metadata(match_id)
    #
    #     match_tables.append(match_dict)
    #     player_tables.append(player_dicts)
    #
    #     # Process the large match-specific tables
    #     frame_df, tracking_df = process_tracking(
    #         match_id,
    #         player_df,
    #     )
    #
    #     frame_df.write_parquet(f"data/processed/frames/{match_id}.parquet")
    #
    #     tracking_df.write_parquet(f"data/processed/tracking/{match_id}.parquet")
    #
    # # Combine only the small metadata tables
    # pl.DataFrame(match_tables.write_parquet("data/processed/matches.parquet")
    #
    # pl.DataFrame(itertools.chain.from_iterable(player_tables)).write_parquet("data/processed/players.parquet")
