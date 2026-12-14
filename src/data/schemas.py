"""Physical Parquet contracts; nullable values are allowed unless validated separately."""
import polars as pl

MATCHES = {
    "match_id": pl.Int64, "home_team_id": pl.Int64, "away_team_id": pl.Int64,
    "home_team_name": pl.String, "away_team_name": pl.String,
    "pitch_length": pl.Float64, "pitch_width": pl.Float64,
    "home_direction_p1": pl.Int64, "home_direction_p2": pl.Int64, "fps": pl.Float64,
    "has_tracking": pl.Boolean, "has_dynamic_events": pl.Boolean, "has_phases": pl.Boolean,
}
PLAYERS = {
    "match_id": pl.Int64, "player_id": pl.Int64, "player_fullname": pl.String,
    "player_shortname": pl.String, "team_id": pl.Int64, "is_home": pl.Boolean,
    "shirt_number": pl.Int64, "position": pl.String, "is_goalkeeper": pl.Boolean,
    "start_time_s": pl.Float64, "end_time_s": pl.Float64, "did_play": pl.Boolean,
    "is_starter": pl.Boolean, "played_until_end": pl.Boolean,
    "participation_known": pl.Boolean,
}
PARTICIPATION = {
    "match_id": pl.Int64, "player_id": pl.Int64, "team_id": pl.Int64,
    "sequence_id": pl.Int64, "frame_start": pl.Int64, "frame_end": pl.Int64,
    "period": pl.Int8,
}
FRAMES = {
    "match_id": pl.Int64, "frame": pl.Int64, "period": pl.Int8,
    "timestamp": pl.String, "time_s": pl.Float64,
    "ball_x": pl.Float32, "ball_y": pl.Float32, "ball_z": pl.Float32,
    "ball_is_detected": pl.Boolean, "possession_player_id": pl.Int64,
    "possession_group": pl.String, "possession_team_id": pl.Int64,
    **{name: pl.Int32 for name in (
        "n_raw_home_players", "n_raw_away_players", "n_unknown_roster_players",
        "n_detected_players", "n_extrapolated_players", "n_unknown_detection_players",
        "n_expected_home_players", "n_expected_away_players", "n_valid_home_players",
        "n_valid_away_players", "n_detected_valid_home_players", "n_detected_valid_away_players",
        "n_extrapolated_valid_home_players", "n_extrapolated_valid_away_players",
        "n_unknown_detection_valid_home_players", "n_unknown_detection_valid_away_players",
        "n_inactive_tracked_players", "n_unknown_participation_tracked_players",
    )},
    "home_detection_fraction": pl.Float64, "away_detection_fraction": pl.Float64,
    "valid_ball_position": pl.Boolean, "valid_snapshot": pl.Boolean, "in_play": pl.Boolean,
}
TRACKING = {
    "match_id": pl.Int64, "frame": pl.Int64, "period": pl.Int8, "player_id": pl.Int64,
    "x": pl.Float64, "y": pl.Float64, "is_detected": pl.Boolean,
    "is_goalkeeper": pl.Boolean, "team_id": pl.Int64, "participation_sequence_id": pl.Int64,
    "is_active": pl.Boolean, "participation_status": pl.String,
    "valid_position": pl.Boolean, "outside_pitch": pl.Boolean, "is_interpolated": pl.Boolean,
    "has_frame_gap": pl.Boolean, "raw_step_speed": pl.Float32, "implausible_raw_jump": pl.Boolean,
    "vx": pl.Float32, "vy": pl.Float32, "speed": pl.Float32,
    "implausible_smoothed_speed": pl.Boolean, "valid_velocity": pl.Boolean, "valid_player": pl.Boolean,
}


def conform(df: pl.DataFrame, schema: dict) -> pl.DataFrame:
    missing = set(schema) - set(df.columns)
    if missing:
        raise ValueError(f"Missing output columns: {sorted(missing)}")
    return df.select(pl.col(name).cast(dtype, strict=True) for name, dtype in schema.items())


def unique_keys(df: pl.DataFrame, keys: list[str], *, nullable: tuple[str, ...] = ()) -> None:
    for key in keys:
        if key not in nullable and df[key].null_count():
            raise ValueError(f"Null key: {key}")
    if df.select(keys).is_duplicated().any():
        raise ValueError(f"Duplicate keys: {keys}")
