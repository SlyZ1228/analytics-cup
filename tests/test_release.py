"""Portable synthetic release integrity checks; no study data or network."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import polars as pl
from src.analysis import release as r
from src.analysis.release_checks import checkpoints, check_frozen


def tables():
    frames, players, diagnostics = [], [], []
    context = {c: True if t == pl.Boolean else 1 if t == pl.Int64 else "a" if t == pl.String else 9.9
               for c, t in r.CONTEXT.items()}
    context.update(episode_id="1:chain:1", attacking_team_id=2)
    for i in range(-4, 7):
        key = dict(empirical_config_id="synthetic", analysis_config_id="a", episode_id="1:chain:1",
                   match_id=1, period=1, requested_frame=100 + i * 5,
                   defending_team_id=1, attacking_team_id=2, relative_time_s=i / 2)
        for scheme in sorted(r.SCHEMES):
            row = {c: None for c in r.FRAME}
            row.update({c: 0. for c, t in r.FRAME.items() if t == pl.Float64})
            row.update(key, weight_scheme=scheme, defensive_control=.5, attacking_control=.5,
                       mean_local_fragility=.2, max_individual_criticality=.1, dependency_concentration=.5,
                       local_worst_case_control=.3, global_worst_case_control=.4,
                       dependency_defined=True, numerical_horizon_warning=False)
            frames.append(row)
        for pid in range(10, 20):
            row = {c: None for c in r.PLAYER}
            row.update({c: 0. for c, t in r.PLAYER.items() if t == pl.Float64})
            row.update(key, weight_scheme="fixed_15m", player_id=pid, team_id=1,
                       replacement_capacity=None, replacement_defined=False,
                       is_active_logical_presser=False, is_active_physical_member=False, is_chain_actor=False)
            players.append(row)
        row = {c: 0. if t == pl.Float64 else None for c, t in r.DIAG.items()}
        row.update(key, status="success", targets=3, batch_size=96, numerical_horizon_warning=False)
        diagnostics.append(row)
    return (pl.DataFrame(frames, schema=r.FRAME), pl.DataFrame(players, schema=r.PLAYER),
            pl.DataFrame(diagnostics, schema=r.DIAG), pl.DataFrame([context], schema=r.CONTEXT))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.values = tables()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def publish(self):
        names = ["frame_metrics.parquet", "player_metrics.parquet", "evaluation_diagnostics.parquet", "episode_context.parquet"]
        manifest = {"format": "pcfrag_derived_release_v1", "study_id": "synthetic", "tables": {},
                    "checkpoints": checkpoints(self.values[0], self.values[3])}
        for name, df in zip(names, self.values):
            path = self.root / name
            df.write_parquet(path)
            manifest["tables"][name] = {"rows": df.height, "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "schema": {c: str(t) for c, t in df.schema.items()}}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def test_synthetic_structure_and_null_semantics(self):
        r.validate_tables(*self.values)
        self.assertEqual(self.values[1]["replacement_capacity"].null_count(), 110)

    def test_exact_parquet_roundtrip(self):
        self.publish()
        # This fixture tests the reader; frozen real-study counts are separately
        # tested below and by the real export/read smoke, not invented here.
        with patch("src.analysis.release.check_frozen"):
            loaded = r.read_release(self.root)
        for original, actual in zip(self.values, loaded):
            self.assertTrue(original.equals(actual))

    def test_missing_file(self):
        self.publish()
        (self.root / "frame_metrics.parquet").unlink()
        with self.assertRaises(FileNotFoundError):
            r.read_release(self.root)

    def test_tampered_bytes(self):
        self.publish()
        with (self.root / "frame_metrics.parquet").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            r.read_release(self.root)

    def test_manifest_traversal_and_missing_entry(self):
        manifest = self.publish()
        manifest["tables"]["../outside.parquet"] = manifest["tables"].pop("frame_metrics.parquet")
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest"):
            r.read_release(self.root)

    def test_duplicate_and_missing_keys(self):
        f, p, d, e = self.values
        for bad in [pl.concat([f, f.head(1)]), f.with_columns(pl.lit(None, dtype=pl.String).alias("episode_id"))]:
            with self.assertRaises(ValueError):
                r.validate_tables(bad, p, d, e)

    def test_clock_and_team_alignment(self):
        f, p, d, e = self.values
        for bad in [f.with_columns((pl.col("requested_frame") + (pl.col("relative_time_s") == 3).cast(pl.Int64)).alias("requested_frame")),
                    f.with_columns(pl.lit(9).cast(pl.Int64).alias("defending_team_id"))]:
            with self.assertRaises(ValueError):
                r.validate_tables(bad, p, d, e)

    def test_schema_and_nonfinite(self):
        f, p, d, e = self.values
        for bad in [f.with_columns(pl.lit(1.).alias("ball_x")),
                    f.with_columns(pl.lit(float("inf")).alias("defensive_control")),
                    f.with_columns(pl.lit(None, dtype=pl.Float64).alias("defensive_control"))]:
            with self.assertRaises(ValueError):
                r.validate_tables(bad, p, d, e)

    def test_candidate_coverage_and_diagnostic_join(self):
        f, p, d, e = self.values
        with self.assertRaises(ValueError):
            r.validate_tables(f, p.head(109), d, e)
        with self.assertRaises(ValueError):
            r.validate_tables(f, p, d.with_columns((pl.col("relative_time_s") + .1).alias("relative_time_s")), e)

    def test_undefined_flags_and_worst_case_identity(self):
        f, p, d, e = self.values
        with self.assertRaises(ValueError):
            r.validate_tables(f, p.with_columns(pl.lit(True).alias("replacement_defined")), d, e)
        with self.assertRaises(ValueError):
            r.validate_tables(f.with_columns(pl.lit(.9).alias("local_worst_case_control")), p, d, e)

    def test_frozen_acceptance_cannot_be_faked_by_small_fixture(self):
        with self.assertRaises(ValueError):
            check_frozen(checkpoints(self.values[0], self.values[3]))
        self.publish()
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            r.read_release(self.root)

    def test_numerical_diagnostics_cannot_be_missing_or_out_of_tolerance(self):
        f, p, d, e = self.values
        for bad in [d.with_columns(pl.lit(None, dtype=pl.Float64).alias("mass_error")),
                    d.with_columns(pl.lit(1e-8).alias("mass_error"))]:
            with self.assertRaises(ValueError):
                r.validate_tables(f, p, bad, e)

    def test_manifest_schema_tampering(self):
        manifest = self.publish()
        manifest["tables"]["frame_metrics.parquet"]["schema"]["defensive_control"] = "Float32"
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            r.read_release(self.root)


if __name__ == "__main__":
    unittest.main()
