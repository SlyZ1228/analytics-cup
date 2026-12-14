"""Provider sequence extraction and conservative frame membership.

Endpoint inclusion is unresolved locally: only strict interiors are confirmed;
both original endpoints are retained, marked ambiguous, and excluded from QC.
Period summaries without sequences are not promoted to uninterrupted intervals.
"""
import polars as pl
from src.data import schemas


def extract_participation(meta: dict) -> pl.DataFrame:
    periods = {p["name"]: p for p in meta["match_periods"]}
    rows = []
    for player in meta["players"]:
        previous = None
        sequences = (player.get("playing_time") or {}).get("sequences") or []
        for index, seq in enumerate(sorted(sequences, key=lambda s: s["start_frame"])):
            start, end = seq["start_frame"], seq["end_frame"]
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool) or start > end or start < 0):
                raise ValueError(f"Invalid participation endpoints: {seq}")
            if previous is not None and start <= previous:
                raise ValueError(f"Overlapping participation for player {player['id']}")
            period = periods.get(seq.get("period"))
            if period is None or not period["start_frame"] <= start <= end <= period["end_frame"]:
                raise ValueError(f"Participation/period mismatch: {seq}")
            rows.append(dict(match_id=meta["id"], player_id=player["id"], team_id=player["team_id"],
                             sequence_id=index, frame_start=start, frame_end=end, period=period["period"]))
            previous = end
    result = pl.DataFrame(rows, schema=schemas.PARTICIPATION)
    schemas.unique_keys(result, ["match_id", "player_id", "sequence_id"])
    return result.sort("match_id", "player_id", "frame_start", "sequence_id")


def activity_tables(frames, players, participation, home_id, away_id):
    """Return confirmed membership, independent expected counts, ambiguous boundaries."""
    mid = frames["match_id"][0]
    part = participation.filter(pl.col("match_id") == mid)
    interiors = part.filter(pl.col("frame_end") - pl.col("frame_start") > 1).with_columns(
        pl.int_ranges(pl.col("frame_start") + 1, pl.col("frame_end")).alias("frame")
    ).explode("frame")
    # Use globally unique raw frame IDs; check period rather than matching null keys implicitly.
    interiors = interiors.join(frames.select("match_id", "frame", pl.col("period").alias("_raw_period")),
                               on=["match_id", "frame"], how="inner", validate="m:1")
    if interiors.filter(pl.col("period") != pl.col("_raw_period")).height:
        raise ValueError("Participation interior contradicts raw frame period")
    interiors = interiors.filter(pl.col("_raw_period").is_not_null())
    membership = interiors.select("match_id", "frame", "period", "player_id", "team_id",
                                  pl.col("sequence_id").alias("participation_sequence_id"))
    schemas.unique_keys(membership, ["match_id", "frame", "player_id"])
    boundaries = pl.concat([
        part.select("match_id", "player_id", "team_id", pl.col(endpoint).alias("frame"))
        for endpoint in ("frame_start", "frame_end")
    ]).unique()
    boundary_flags = boundaries.select("match_id", "frame", "player_id").unique().with_columns(pl.lit(True).alias("_boundary"))
    expected = frames.select("match_id", "frame", "period")
    for label, team in (("home", home_id), ("away", away_id)):
        counts = membership.filter(pl.col("team_id") == team).group_by("match_id", "frame").agg(
            pl.col("player_id").n_unique().cast(pl.Int32).alias(f"n_expected_{label}_players")
        )
        ambiguous = boundaries.filter(pl.col("team_id") == team).select("match_id", "frame").unique().with_columns(pl.lit(True).alias("_ambiguous"))
        unknown = players.filter((pl.col("team_id") == team) & ~pl.col("participation_known")).height > 0
        expected = expected.join(counts, on=["match_id", "frame"], how="left", validate="1:1").join(
            ambiguous, on=["match_id", "frame"], how="left", validate="1:1"
        ).with_columns(
            pl.when(pl.col("period").is_in([1, 2]).fill_null(False)
                    & ~pl.col("_ambiguous").fill_null(False) & pl.lit(not unknown))
            .then(pl.col(f"n_expected_{label}_players").fill_null(0)).otherwise(None)
            .cast(pl.Int32).alias(f"n_expected_{label}_players")
        ).drop("_ambiguous")
    return membership, expected.drop("period"), boundary_flags
