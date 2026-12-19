"""Compare an already acquired one-match reproduction to local reference data.

Does not fetch raw files again or print source records. Requires local originals.
CSV byte hashes may differ because of CRLF/LF; this is reported and only the
actual source_sha256 column may differ in normalized annotation tables.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def main():
    from src.analysis.evaluate import evaluate_snapshot
    from src.data.snapshots import load_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/reproduction/release_remote_1874553"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    report = json.loads((args.output / "source_publication.json").read_text())
    if report["match_id"] != 1874553 or report["status"] != "success":
        raise ValueError("This bounded comparison uses the documented match 1874553")
    byte_checks = {}
    for record in report["source"]:
        if "file" not in record:
            continue
        raw = (args.raw / "1874553" / record["file"]).read_bytes()
        exact = hashlib.sha256(raw).hexdigest() == record["sha256"]
        lf_equal = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == record["sha256"]
        byte_checks[record["file"]] = {"exact": exact, "lf_equal": lf_equal}
        if not exact and not (record["file"].endswith(".csv") and lf_equal):
            raise ValueError("Unexplained source content difference: " + record["file"])
    logical = {}
    for name in ["matches.parquet", "players.parquet", "participation.parquet", "frames/1874553.parquet",
                 "tracking/1874553.parquet", "events/1874553.parquet", "phases/1874553.parquet"]:
        a = pl.read_parquet(args.output / "processed" / name)
        b = pl.read_parquet(args.processed / name)
        if "/" not in name:
            b = b.filter(pl.col("match_id") == 1874553)
        different = [c for c in a.columns if c in b.columns and not a[c].equals(b[c])]
        allowed = ["source_sha256"] if name.startswith(("events/", "phases/")) else []
        if a.schema != b.schema or a.height != b.height or any(c not in allowed for c in different):
            raise ValueError("Logical product mismatch: " + name)
        logical[name] = {"rows": a.height, "columns": a.width, "differing_columns": different}
    remote = load_snapshot(1874553, 2, 46799, processed_dir=args.output / "processed")
    local = load_snapshot(1874553, 2, 46799, processed_dir=args.processed)
    for name in ["player_ids", "team_ids", "positions", "velocities", "ball_position", "goalkeeper_mask",
                 "detected_mask", "extrapolated_mask", "shirt_numbers"]:
        np.testing.assert_array_equal(getattr(remote, name), getattr(local, name))
    targets = np.array([(x, y) for y in [-10., 0., 10.] for x in [-30., 0., 30.]])
    a = evaluate_snapshot(remote, 1802, targets=targets, batch_size=3)
    b = evaluate_snapshot(local, 1802, targets=targets, batch_size=3)
    np.testing.assert_array_equal(a.baseline.individual_control, b.baseline.individual_control)
    np.testing.assert_array_equal(a.criticality.individual_criticality, b.criticality.individual_criticality)
    result = {"byte_comparison": byte_checks, "logical_products": logical, "snapshot": [1874553, 2, 46799],
              "players": 22, "targets": 9, "baseline_and_criticality_max_difference": 0.,
              "acquired_bytes": sum(r["bytes"] for r in report["source"]),
              "processing_seconds": report["seconds"], "peak_memory_measured": False}
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
