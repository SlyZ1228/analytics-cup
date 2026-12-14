"""Inventory-driven, single-match-at-a-time preprocessing and staged Parquet writes."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import polars as pl

from src.data import schemas
from src.data.preprocess import ROOT, process_metadata, process_tracking

DEFAULT_PROCESSED = ROOT / "data/processed"


def load_match_inventory(path: Path) -> list[int]:
    with Path(path).open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("matches.json must be a nonempty list of match records")
    ids = []
    for record in records:
        value = record.get("id") if isinstance(record, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Malformed inventory ID: {value!r}")
        ids.append(value)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate inventory IDs")
    return sorted(ids)


def build_global_metadata(raw_dir: Path):
    ids = load_match_inventory(raw_dir / "matches.json")
    tables = [process_metadata(mid, raw_dir=raw_dir) for mid in ids]
    matches, players, participation = [
        pl.concat([row[i] for row in tables]) for i in range(3)
    ]
    matches = matches.sort("match_id")
    players = players.sort("match_id", "player_id")
    participation = participation.sort("match_id", "player_id", "sequence_id")
    schemas.unique_keys(matches, ["match_id"])
    schemas.unique_keys(players, ["match_id", "player_id"])
    schemas.unique_keys(participation, ["match_id", "player_id", "sequence_id"])
    return ids, matches, players, participation


def publication_path(processed_dir: Path, match_id: int) -> Path:
    return processed_dir / "diagnostics" / f"{match_id}_publication.json"


def _write_json_atomic(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def publish_tables(tables: dict[Path, pl.DataFrame], *, marker: Path | None = None):
    """Stage/read back every file before replacing any. Per-file atomic, NOT a transaction.

    A pair marker blocks snapshot loading during/after partial publication. A stage
    failure leaves existing destinations and the previous success marker untouched.
    """
    staged = []
    replaced = []
    try:
        for path, df in tables.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
            staged.append((temp, path))
            df.write_parquet(temp)
            restored = pl.read_parquet(temp)
            if restored.schema != df.schema or not restored.equals(df):
                raise ValueError(f"Parquet round-trip mismatch: {path}")
        if marker:
            _write_json_atomic(
                marker, {"status": "publishing", "paths": [str(p) for p in tables]}
            )
        for temp, path in staged:
            os.replace(temp, path)
            replaced.append(str(path))
        if marker:
            _write_json_atomic(
                marker,
                {
                    "status": "success",
                    "rows": {p.name: d.height for p, d in tables.items()},
                    "paths": [str(p) for p in tables],
                },
            )
    except Exception as exc:
        if replaced:
            if marker:
                _write_json_atomic(
                    marker,
                    {
                        "status": "partial_publication",
                        "replaced": replaced,
                        "error": str(exc),
                    },
                )
            raise RuntimeError(
                f"Partial publication; replaced {replaced}; successful rerun required"
            ) from exc
        raise
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)


def validate_match_outputs(frames, tracking, match_id):
    if frames.schema != pl.Schema(schemas.FRAMES) or tracking.schema != pl.Schema(
        schemas.TRACKING
    ):
        raise ValueError("Output schema mismatch")
    schemas.unique_keys(frames, ["match_id", "frame"])
    schemas.unique_keys(
        tracking.filter(pl.col("player_id").is_not_null()),
        ["match_id", "period", "frame", "player_id"],
        nullable=("period",),
    )
    for df in (frames, tracking):
        if df.height and df["match_id"].unique().to_list() != [match_id]:
            raise ValueError("Mixed match IDs")
    for name in (
        "is_active",
        "valid_position",
        "valid_velocity",
        "valid_player",
        "is_interpolated",
    ):
        if tracking[name].null_count():
            raise ValueError(f"Null derived flag {name}")
    for name in ("valid_snapshot", "valid_ball_position"):
        if frames[name].null_count():
            raise ValueError(f"Null derived flag {name}")
    for side in ("home", "away"):
        total = sum(
            frames[f"{prefix}_{side}_players"]
            for prefix in (
                "n_detected_valid",
                "n_extrapolated_valid",
                "n_unknown_detection_valid",
            )
        )
        if not total.equals(frames[f"n_valid_{side}_players"]):
            raise ValueError("Valid provenance counts do not reconcile")


def quality_summary(frames, tracking) -> dict:
    valid = frames.filter(pl.col("valid_snapshot"))
    supported = frames["period"].is_in([1, 2]).fill_null(False)
    expected = (
        (frames["n_expected_home_players"] == 11)
        & (frames["n_expected_away_players"] == 11)
    ).fill_null(False)
    complete = (frames["n_valid_home_players"] == 11) & (
        frames["n_valid_away_players"] == 11
    )
    finite = frames["valid_ball_position"]
    result = {
        "frame_rows": frames.height,
        "player_rows": tracking.height,
        "empty_player_frames": int(
            (
                (
                    frames["n_raw_home_players"]
                    + frames["n_raw_away_players"]
                    + frames["n_unknown_roster_players"]
                )
                == 0
            ).sum()
        ),
        "null_period_frames": frames["period"].null_count(),
        "supported_period_frames": int(supported.sum()),
        "invalid_positions": int((~tracking["valid_position"]).sum()),
        "invalid_velocities": int((~tracking["valid_velocity"]).sum()),
        "null_velocities": tracking["speed"].null_count(),
        "frame_gap_rows": int(tracking["has_frame_gap"].sum()),
        "raw_jumps": int(tracking["implausible_raw_jump"].sum()),
        "smoothed_speed_flags": int(tracking["implausible_smoothed_speed"].sum()),
        "outside_pitch_rows": int(tracking["outside_pitch"].sum()),
        "max_abs_x": tracking["x"].filter(tracking["valid_position"]).abs().max(),
        "max_abs_y": tracking["y"].filter(tracking["valid_position"]).abs().max(),
        "unknown_roster_entries": int(frames["n_unknown_roster_players"].sum()),
        "inactive_tracked_entries": int(frames["n_inactive_tracked_players"].sum()),
        "unknown_participation_entries": int(
            frames["n_unknown_participation_tracked_players"].sum()
        ),
        "detected_rows": int((tracking["is_detected"] == True).sum()),
        "extrapolated_rows": int((tracking["is_detected"] == False).sum()),
        "unknown_detection_rows": tracking["is_detected"].null_count(),
        "ball_detected_frames": int((frames["ball_is_detected"] == True).sum()),
        "ball_extrapolated_frames": int((frames["ball_is_detected"] == False).sum()),
        "ball_unknown_detection_frames": frames["ball_is_detected"].null_count(),
        "finite_ball_frames": int(finite.sum()),
        "expected_11v11_frames": int(expected.sum()),
        "unknown_expected_frames": int(
            (
                frames["n_expected_home_players"].is_null()
                | frames["n_expected_away_players"].is_null()
            ).sum()
        ),
        "complete_valid_roster_frames": int(complete.sum()),
        "valid_snapshot_frames": valid.height,
        "valid_fraction_all": valid.height / frames.height if frames.height else None,
        "valid_fraction_supported": valid.height / supported.sum()
        if supported.sum()
        else None,
        "valid_known_possession_frames": valid.height
        - valid["possession_team_id"].null_count(),
        "valid_known_carrier_frames": valid.height
        - valid["possession_player_id"].null_count(),
        "duplicate_identified_keys": 0,
        "possession_conflicts": 0,
        "row_counts_reconciled": True,
        "funnel_supported": int(supported.sum()),
        "funnel_ball": int((supported & finite).sum()),
        "funnel_expected": int((supported & finite & expected).sum()),
        "funnel_complete": int((supported & finite & expected & complete).sum()),
    }
    for side in ("home", "away"):
        for label, q in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95)):
            result[f"{side}_detection_{label}"] = valid[
                f"{side}_detection_fraction"
            ].quantile(q)
    return result


def preprocess_all(
    requested_ids=None,
    *,
    raw_dir=ROOT / "data/raw",
    processed_dir=DEFAULT_PROCESSED,
    diagnostics=False,
):
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    ids, matches, players, participation = build_global_metadata(raw_dir)
    selected = set(ids if requested_ids is None else requested_ids)
    if selected - set(ids):
        raise ValueError(
            f"Requested matches absent from inventory: {sorted(selected - set(ids))}"
        )
    publish_tables(
        {
            processed_dir / "matches.parquet": matches,
            processed_dir / "players.parquet": players,
            processed_dir / "participation.parquet": participation,
        },
        marker=processed_dir / "diagnostics/metadata_publication.json",
    )
    reports = []
    for mid in ids:
        paths = [
            processed_dir / table / f"{mid}.parquet" for table in ("frames", "tracking")
        ]
        row = {
            "match_id": mid,
            "has_tracking": bool(
                matches.filter(pl.col("match_id") == mid)["has_tracking"][0]
            ),
            "status": "not_selected",
            "error_stage": None,
            "error_message": None,
            "elapsed_seconds": 0.0,
            "existing_frame_output": paths[0].is_file(),
            "existing_tracking_output": paths[1].is_file(),
        }
        frames = tracking = None
        if mid in selected:
            start = time.perf_counter()
            stage = "tracking"
            if not row["has_tracking"]:
                row.update(
                    status="missing_tracking",
                    error_stage="input",
                    error_message="Tracking JSONL is missing",
                )
            else:
                try:
                    frames, tracking = process_tracking(
                        mid,
                        players,
                        participation,
                        matches.filter(pl.col("match_id") == mid),
                        raw_dir=raw_dir,
                        diagnostics=diagnostics,
                    )
                    stage = "validation"
                    validate_match_outputs(frames, tracking, mid)
                    summary = quality_summary(frames, tracking)
                    stage = "publication"
                    publish_tables(
                        dict(zip(paths, (frames, tracking))),
                        marker=publication_path(processed_dir, mid),
                    )
                    row.update(summary, status="success")
                except Exception as exc:
                    row.update(
                        status="failed_not_refreshed",
                        error_stage=stage,
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                finally:
                    frames = tracking = None
            row["elapsed_seconds"] = time.perf_counter() - start
            print(
                f"{mid}: {row['status']} valid={row.get('valid_snapshot_frames', 'NA')} ({row['elapsed_seconds']:.2f}s)"
            )
        reports.append(row)
    report = pl.from_dicts(reports, infer_schema_length=None)
    count_names = [
        c
        for c in report.columns
        if c not in ("match_id",) and report.schema[c].is_integer()
    ]
    report = report.with_columns(
        pl.col(count_names).cast(pl.Int64),
        pl.col("match_id").cast(pl.Int64),
        pl.col("error_stage").cast(pl.String),
        pl.col("error_message").cast(pl.String),
    )
    publish_tables({processed_dir / "diagnostics/tracking_quality.parquet": report})
    extras = sorted(
        p.name
        for p in raw_dir.iterdir()
        if p.is_dir() and p.name not in {str(mid) for mid in ids}
    )
    _write_json_atomic(
        processed_dir / "diagnostics/run.json",
        {
            "inventory": ids,
            "selected": sorted(selected),
            "extra_directories": extras,
            "timing": "per selected match: processing, QC, staging/readback and publication",
            "endpoint_policy": "strict interiors confirmed; both original endpoints ambiguous",
        },
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", type=int, action="append", dest="match_ids")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    try:
        report = preprocess_all(
            args.match_ids,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            diagnostics=args.diagnostics,
        )
    except Exception as exc:
        print(f"Preflight/publication failed: {type(exc).__name__}: {exc}")
        return 1
    return int(
        report.filter(
            pl.col("status").is_in(["failed_not_refreshed", "missing_tracking"])
        ).height
        > 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
