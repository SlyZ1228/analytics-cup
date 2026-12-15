"""Small synthetic fixtures only. Run: python -B -m unittest discover -s tests -v."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl

from src.data import schemas
from src.data.preprocess import process_metadata, process_tracking, ROOT
from src.data.pipeline import (load_match_inventory, preprocess_all, publish_tables,
                               publication_path, validate_match_outputs)
from src.data.snapshots import load_snapshot


def fixture(mid=1):
    players = []
    for pid in range(1, 23):
        players.append(dict(id=pid, first_name="Player", last_name=str(pid), short_name=str(pid),
            team_id=10 if pid <= 11 else 20, number=pid,
            player_role={"name": "Goalkeeper" if pid in (1, 12) else "Center Back"},
            start_time="00:00:00", end_time=None,
            playing_time={"total": {"minutes_played": 1}, "by_period": [], "sequences": [
                {"period": "period_1", "start_frame": 0, "end_frame": 200},
                {"period": "period_2", "start_frame": 210, "end_frame": 400}]}))
    meta = dict(id=mid, home_team={"id": 10, "name": "Home"}, away_team={"id": 20, "name": "Away"},
                pitch_length=105, pitch_width=68, home_team_side=["left_to_right", "right_to_left"], players=players,
                match_periods=[{"name": "period_1", "period": 1, "start_frame": 0, "end_frame": 200},
                               {"name": "period_2", "period": 2, "start_frame": 210, "end_frame": 400}])
    records = []
    for i in range(12):
        records.append(dict(frame=10+i, period=1, timestamp=f"00:00:{1+i/10:05.2f}",
            ball_data={"x": 0., "y": 1., "z": None, "is_detected": None},
            possession={"player_id": None, "group": None}, player_data=[
                {"player_id": pid, "x": float(pid-11) + i*.2, "y": float(pid % 3),
                 "is_detected": None if pid==22 else pid % 2 == 0} for pid in range(1, 23)]))
    return meta, records


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "data/derived").mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "data/derived")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.out = self.root / "processed"
        self.raw.mkdir()
        self.meta, self.rows = fixture()
        self.write()

    def write(self, mid=1, meta=None, rows=None):
        directory = self.raw / str(mid)
        directory.mkdir(exist_ok=True)
        (directory / f"{mid}_match.json").write_text(json.dumps(meta or self.meta), encoding="utf-8")
        (directory / f"{mid}_tracking_extrapolated.jsonl").write_text(
            "\n".join(json.dumps(r) for r in (self.rows if rows is None else rows)), encoding="utf-8")
        (self.raw / "matches.json").write_text(json.dumps([{"id": int(p.name)} for p in self.raw.iterdir() if p.is_dir() and p.name.isdigit()]), encoding="utf-8")

    def process(self, *, in_memory=False):
        self.write()
        m, p, a = process_metadata(1, raw_dir=self.raw)
        if in_memory:
            # NaN/Infinity are not JSON numbers. Exercise numerical QC directly,
            # while ordinary fixtures continue through the real JSONL reader.
            with patch("src.data.preprocess.pl.read_ndjson", return_value=pl.from_dicts(self.rows)):
                return process_tracking(1, p, a, m, raw_dir=self.raw)
        return process_tracking(1, p, a, m, raw_dir=self.raw)

    def test_constant_vector_warmup_and_schema(self):
        f, t = self.process()
        self.assertEqual(t.schema, pl.Schema(schemas.TRACKING))
        self.assertEqual(f.schema, pl.Schema(schemas.FRAMES))
        p = t.filter(pl.col("player_id") == 1)
        self.assertEqual(p["vx"].head(5).null_count(), 5)
        np.testing.assert_allclose(p["vx"].drop_nulls().to_numpy(), 2., atol=1e-5)
        self.assertTrue(p["valid_velocity"][5])
        self.assertTrue(f["valid_snapshot"][-1])
        self.assertEqual(f["in_play"].null_count(), f.height)
        validate_match_outputs(f, t, 1)

    def test_stationary(self):
        for row in self.rows:
            for player in row["player_data"]: player["x"] = 1.
        _, t = self.process()
        self.assertTrue((t["speed"].drop_nulls() == 0).all())

    def test_gap(self):
        del self.rows[3]
        _, t = self.process()
        p = t.filter(pl.col("player_id") == 1)
        self.assertEqual(p.filter(pl.col("frame").is_between(14, 18))["vx"].null_count(), 5)
        self.assertTrue(p.filter(pl.col("frame") == 19)["valid_velocity"].item())

    def test_period_break(self):
        for row in self.rows[6:]: row.update(period=2, frame=row["frame"]+200)
        _, t = self.process()
        p = t.filter((pl.col("player_id") == 1) & (pl.col("period") == 2))
        self.assertEqual(p["vx"].head(5).null_count(), 5)

    def test_jump_and_recovery(self):
        for row in self.rows[6:]: row["player_data"][0]["x"] += 2.
        _, t = self.process()
        p = t.filter(pl.col("player_id") == 1)
        self.assertTrue(p["implausible_raw_jump"][6])
        self.assertEqual(p["vx"].slice(6, 5).null_count(), 5)
        self.assertTrue(p["valid_velocity"][11])

    def test_invalid_coordinates_recover_common_history(self):
        for value in (None, float("nan"), float("inf"), -float("inf")):
            for coordinate in ("x", "y"):
                with self.subTest(value=value, coordinate=coordinate):
                    self.meta, self.rows = fixture()
                    self.rows[5]["player_data"][0][coordinate] = value
                    _, t = self.process(in_memory=True)
                    p = t.filter(pl.col("player_id") == 1)
                    self.assertFalse(p["valid_position"][5])
                    self.assertEqual(p["vx"].slice(5, 6).null_count(), 6)
                    self.assertEqual(p["vy"].slice(5, 6).null_count(), 6)
                    self.assertTrue(p["valid_velocity"][11])

    def test_threshold_exact_and_outside_pitch(self):
        for i, row in enumerate(self.rows):
            row["player_data"][0]["x"] = 100. + i*1.2
        _, t = self.process()
        p = t.filter(pl.col("player_id") == 1)
        self.assertFalse(p["implausible_raw_jump"].fill_null(False).any())
        self.assertTrue(p["valid_player"][-1])
        self.assertTrue(p["outside_pitch"].all())

    def test_future_independence(self):
        _, before = self.process()
        self.rows[-1]["player_data"][0]["x"] += 20.
        _, after = self.process()
        self.assertTrue(before.filter(pl.col("frame") < 21).equals(after.filter(pl.col("frame") < 21)))

    def test_missing_defender_expected_independent(self):
        self.rows[-1]["player_data"].pop()
        f, _ = self.process()
        self.assertEqual(f["n_expected_away_players"][-1], 11)
        self.assertEqual(f["n_valid_away_players"][-1], 10)
        self.assertFalse(f["valid_snapshot"][-1])

    def test_provenance_and_possession_independent(self):
        f, t = self.process()
        self.assertTrue(f["valid_snapshot"][-1])
        self.assertEqual(f["n_unknown_detection_valid_away_players"][-1], 1)
        self.assertEqual(f["n_extrapolated_valid_away_players"][-1], 5)
        self.assertTrue(t.filter(pl.col("player_id") == 22)["valid_player"][-1])
        self.assertTrue(f["possession_team_id"].is_null().all())

    def test_invalid_ball_and_empty_frame_and_null_period(self):
        for value in (None, float("nan"), float("inf")):
            self.rows[-1]["ball_data"]["x"] = value
            f, _ = self.process(in_memory=True)
            self.assertFalse(f["valid_snapshot"][-1])
        self.rows[-1]["period"] = None
        self.rows[-1]["player_data"] = []
        f, t = self.process(in_memory=True)
        self.assertEqual(f.height, 12)
        self.assertEqual(t.height, 11*22)
        self.assertIsNone(f["n_expected_home_players"][-1])
        self.assertIsNone(f["home_detection_fraction"][-1])
        self.assertIsNone(f["away_detection_fraction"][-1])

    def test_unknown_and_inactive_entries_retained(self):
        self.rows[-1]["player_data"].extend([
            {"player_id": None, "x": 0., "y": 0., "is_detected": None},
            {"player_id": None, "x": 0., "y": 0., "is_detected": None},
            {"player_id": 999, "x": 0., "y": 0., "is_detected": False}])
        f, t = self.process()
        self.assertEqual(f["n_unknown_roster_players"][-1], 3)
        self.assertFalse(f["valid_snapshot"][-1])
        self.assertEqual(t["player_id"].null_count(), 2)

    def test_participation_unknown(self):
        self.meta["players"][0]["playing_time"].pop("sequences")
        f, t = self.process()
        self.assertTrue(f["n_expected_home_players"].is_null().all())
        self.assertTrue((t.filter(pl.col("player_id") == 1)["participation_status"] == "unknown").all())
        self.assertFalse(f["valid_snapshot"].any())

    def test_participation_break_boundaries_and_imbalance(self):
        self.meta["players"][0]["playing_time"]["sequences"] = [
            {"period": "period_1", "start_frame": 0, "end_frame": 15},
            {"period": "period_1", "start_frame": 17, "end_frame": 200}]
        f, t = self.process()
        self.assertIsNone(f.filter(pl.col("frame") == 15)["n_expected_home_players"].item())
        self.assertEqual(f.filter(pl.col("frame") == 16)["n_expected_home_players"].item(), 10)
        p = t.filter(pl.col("player_id") == 1)
        self.assertTrue(p.filter(pl.col("frame") >= 18)["vx"].is_null().all())
        self.assertEqual(p.filter(pl.col("frame") == 16)["participation_status"].item(), "inactive")

    def test_overlap_and_duplicate_errors(self):
        self.meta["players"][0]["playing_time"]["sequences"] *= 2
        with self.assertRaisesRegex(ValueError, "Overlapping"): self.process()
        self.meta, self.rows = fixture()
        self.rows[-1]["player_data"].append(self.rows[-1]["player_data"][0].copy())
        with self.assertRaisesRegex(ValueError, "duplicate"): self.process()
        self.meta, self.rows = fixture()
        self.meta["players"].append(self.meta["players"][0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate"): self.process()

    def test_metadata_validation_and_unused(self):
        for key, value in (("id", 2), ("pitch_width", 0), ("home_team_side", ["bad", "right_to_left"])):
            self.meta, self.rows = fixture();self.meta[key] = value
            with self.assertRaises(ValueError): self.process()
        self.meta, self.rows = fixture()
        p = self.meta["players"][0].copy();p.update(id=999, start_time=None, end_time=None,
            playing_time={"total": None, "by_period": [], "sequences": []})
        self.meta["players"].append(p);self.write()
        _, roster, part = process_metadata(1, raw_dir=self.raw)
        unused = roster.filter(pl.col("player_id") == 999)
        self.assertTrue(unused["participation_known"].item())
        self.assertIsNone(unused["start_time_s"].item())
        self.assertFalse(unused["did_play"].item())

    def test_possession_fallback_conflict(self):
        self.rows[-1]["possession"] = {"player_id": None, "group": "home team"}
        f, _ = self.process();self.assertEqual(f["possession_team_id"][-1], 10)
        self.rows[-1]["possession"] = {"player_id": 12, "group": None}
        f, _ = self.process();self.assertEqual(f["possession_team_id"][-1], 20)
        self.rows[-1]["possession"] = {"player_id": 12, "group": "home team"}
        with self.assertRaisesRegex(ValueError, "conflicts"): self.process()

    def test_inventory_validation_and_subset(self):
        path = self.raw / "matches.json"
        for bad in ([{"id": 1}, {"id": 1}], [{"id": "1"}], [{"id": True}], {}):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError): load_match_inventory(path)
        self.write();other, rows = fixture(2);self.write(2, other, rows)
        (self.raw / "unlisted").mkdir()
        report = preprocess_all([1], raw_dir=self.raw, processed_dir=self.out)
        self.assertEqual(pl.read_parquet(self.out / "matches.parquet").height, 2)
        self.assertEqual(report["status"].to_list(), ["success", "not_selected"])
        with self.assertRaises(ValueError): preprocess_all([3], raw_dir=self.raw, processed_dir=self.out)

    def publish(self):
        self.write()
        preprocess_all([1], raw_dir=self.raw, processed_dir=self.out)

    def test_persistence_rerun_snapshot_alignment(self):
        self.publish()
        f = pl.read_parquet(self.out / "frames/1.parquet")
        t = pl.read_parquet(self.out / "tracking/1.parquet")
        self.publish()
        self.assertTrue(f.equals(pl.read_parquet(self.out / "frames/1.parquet")))
        self.assertTrue(t.equals(pl.read_parquet(self.out / "tracking/1.parquet")))
        # Deliberately reverse disk rows: every extracted array must follow sorted IDs.
        t.reverse().write_parquet(self.out / "tracking/1.parquet")
        s = load_snapshot(1, 1, 21, processed_dir=self.out)
        np.testing.assert_array_equal(s.player_ids, np.arange(1, 23))
        np.testing.assert_array_equal(s.shirt_numbers, np.arange(1, 23))
        np.testing.assert_allclose(s.positions[:, 0], np.arange(1, 23)-11+2.2)
        self.assertEqual(s.positions.dtype, np.float64)
        self.assertEqual(s.positions.shape, (22, 2))
        self.assertEqual(s.extrapolated_mask.sum(), 11)
        self.assertEqual(s.unknown_detection_mask.sum(), 1)
        self.assertIsNone(s.possession_team_id)
        with self.assertRaisesRegex(ValueError, "Ineligible"): load_snapshot(1, 1, 10, processed_dir=self.out)
        with self.assertRaises(ValueError): load_snapshot(1, 1, 99, processed_dir=self.out)
        with self.assertRaises(ValueError): load_snapshot(1, 3, 21, processed_dir=self.out)

    def test_shirt_numbers_follow_player_identity_through_substitution(self):
        # Duplicate shirt numbers across teams are legitimate. One missing
        # display number must not make otherwise valid geometry ineligible.
        for player in self.meta["players"]:
            player["number"] = (player["id"] - 1) % 11 + 1
        self.meta["players"][4]["number"] = None
        outgoing = self.meta["players"][10]
        outgoing["end_time"] = "00:00:02"
        outgoing["playing_time"]["sequences"] = [
            {"period": "period_1", "start_frame": 0, "end_frame": 20}
        ]
        incoming = copy.deepcopy(outgoing)
        incoming.update(id=31, number=36, start_time="00:00:02", end_time=None)
        incoming["playing_time"]["sequences"] = [
            {"period": "period_1", "start_frame": 20, "end_frame": 200}
        ]
        self.meta["players"].append(incoming)
        for frame in range(22, 28):
            row = copy.deepcopy(self.rows[-1])
            row["frame"] = frame
            for player in row["player_data"]:
                player["x"] += .2
            self.rows.append(row)
        for row in self.rows:
            if row["frame"] >= 20:
                for player in row["player_data"]:
                    if player["player_id"] == 11:
                        player["player_id"] = 31
        self.publish()
        # Neither roster nor tracking disk order may determine shirt alignment.
        for table in ("players.parquet", "tracking/1.parquet"):
            path = self.out / table
            pl.read_parquet(path).reverse().write_parquet(path)
        before = load_snapshot(1, 1, 19, processed_dir=self.out)
        after = load_snapshot(1, 1, 26, processed_dir=self.out)
        before_map = dict(zip(before.player_ids, before.shirt_numbers))
        after_map = dict(zip(after.player_ids, after.shirt_numbers))
        for player_id in before_map.keys() & after_map.keys():
            self.assertEqual(before_map[player_id], after_map[player_id])
        self.assertEqual(before_map[11], 11)
        self.assertNotIn(11, after_map)
        self.assertEqual(after_map[31], 36)
        self.assertEqual(after_map[1], after_map[12])
        self.assertIsNone(after_map[5])
        self.assertEqual(after.shirt_numbers.shape, (22,))
        self.assertEqual(after.shirt_numbers.dtype, np.dtype(object))

    def test_plot_label_text_uses_shirts_and_missing_number_fallback(self):
        # Exercise the real label-creation code without importing plotting
        # libraries, rendering a figure, or running the visualization demo.
        source = ast.parse((ROOT / "src/visualization/pitch.py").read_text())
        helper = next(node for node in source.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_place_player_labels")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "pitch.py", "exec"), namespace)
        class LabelCaptured(Exception):
            pass
        def annotate(text, **kwargs):
            raise LabelCaptured(text)
        canvas = SimpleNamespace(draw=lambda: None, get_renderer=lambda: None)
        ax = SimpleNamespace(
            figure=SimpleNamespace(dpi=72., canvas=canvas),
            transData=SimpleNamespace(transform=np.asarray),
            bbox=SimpleNamespace(x0=-100., y0=-100., x1=100., y1=100.),
            annotate=annotate,
        )
        snapshot = SimpleNamespace(
            positions=np.array([[0., 0.]]), ball_position=np.array([5., 5.]),
            player_ids=np.array([809759]), team_ids=np.array([10]),
            shirt_numbers=np.array([7], dtype=object),
        )
        for anonymize, shirt, expected in ((True, 7, "7"), (False, 7, "809759"), (True, None, "809759")):
            snapshot.shirt_numbers[0] = shirt
            with self.subTest(anonymize=anonymize, shirt=shirt):
                with self.assertRaises(LabelCaptured) as caught:
                    namespace["_place_player_labels"](ax, snapshot, {10: "blue"}, 15,
                                                       anonymize=anonymize)
                self.assertEqual(str(caught.exception), expected)

    def test_snapshot_corruption_and_partial_publication(self):
        self.publish()
        path = self.out / "tracking/1.parquet"
        t = pl.read_parquet(path)
        t.with_columns(pl.when((pl.col("frame") == 21)&(pl.col("player_id") == 1))
            .then(float("nan")).otherwise(pl.col("x")).alias("x")).write_parquet(path)
        with self.assertRaisesRegex(ValueError, "Nonfinite"): load_snapshot(1, 1, 21, processed_dir=self.out)
        publication_path(self.out, 1).write_text('{"status":"partial_publication"}')
        with self.assertRaisesRegex(ValueError, "Incomplete publication"): load_snapshot(1, 1, 21, processed_dir=self.out)

    def test_missing_inputs_visible_and_stage_failure_preserves_old(self):
        self.publish()
        path = self.out / "frames/1.parquet"
        before = path.read_bytes()
        with patch.object(pl.DataFrame, "write_parquet", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError): publish_tables({path: pl.DataFrame({"match_id": [1]})})
        self.assertEqual(path.read_bytes(), before)
        (self.raw / "1/1_tracking_extrapolated.jsonl").unlink()
        report = preprocess_all([1], raw_dir=self.raw, processed_dir=self.out)
        self.assertEqual(report["status"].item(), "missing_tracking")
        self.assertEqual(path.read_bytes(), before)
        (self.raw / "1/1_match.json").unlink()
        with self.assertRaises(FileNotFoundError): preprocess_all([1], raw_dir=self.raw, processed_dir=self.out)

    def test_optional_fields_and_malformed_required_fields(self):
        for row in self.rows:
            row["ball_data"].pop("z")
            row["ball_data"].pop("is_detected")
            for p in row["player_data"]: p.pop("is_detected")
        f, t = self.process()
        self.assertTrue(f["valid_snapshot"][-1])
        self.assertTrue(t["is_detected"].is_null().all())
        self.assertEqual(f["n_unknown_detection_valid_home_players"][-1], 11)
        self.rows[-1]["player_data"][0]["player_id"] = 1.5
        with self.assertRaisesRegex(ValueError, "Noninteger"): self.process()
        self.meta, self.rows = fixture()
        self.rows[-1]["frame"] = 21.5
        with self.assertRaisesRegex(ValueError, "Noninteger"): self.process()

    def test_actual_partial_publication_blocks_loader(self):
        self.publish()
        f = self.out / "frames/1.parquet"
        t = self.out / "tracking/1.parquet"
        original = __import__("os").replace
        def fail_second(src, dst):
            if Path(dst) == t:
                raise OSError("second-file replacement failed")
            return original(src, dst)
        with patch("src.data.pipeline.os.replace", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "Partial publication"):
                publish_tables({f: pl.read_parquet(f), t: pl.read_parquet(t)}, marker=publication_path(self.out, 1))
        self.assertEqual(json.loads(publication_path(self.out, 1).read_text())["status"], "partial_publication")
        with self.assertRaisesRegex(ValueError, "Incomplete publication"):
            load_snapshot(1, 1, 21, processed_dir=self.out)
        self.publish()
        load_snapshot(1, 1, 21, processed_dir=self.out)

    def test_snapshot_duplicate_or_missing_observation_rejected(self):
        self.publish()
        path = self.out / "tracking/1.parquet"
        original = pl.read_parquet(path)
        row = original.filter((pl.col("frame") == 21)&(pl.col("player_id") == 1))
        pl.concat([original, row]).write_parquet(path)
        with self.assertRaisesRegex(ValueError, "exactly 22"): load_snapshot(1, 1, 21, processed_dir=self.out)
        original.filter(~((pl.col("frame") == 21)&(pl.col("player_id") == 1))).write_parquet(path)
        with self.assertRaisesRegex(ValueError, "exactly 22"): load_snapshot(1, 1, 21, processed_dir=self.out)

    def test_nonfinite_history_never_creates_one_axis_vector(self):
        self.rows[5]["player_data"][0]["x"] = None
        _, t = self.process()
        bad = t.filter((pl.col("player_id") == 1)&pl.col("frame").is_between(15, 20))
        self.assertTrue(bad["vx"].is_null().all())
        self.assertTrue(bad["vy"].is_null().all())
        self.assertFalse(bad["valid_velocity"].any())

    def test_long_empty_prefix_schema_inference(self):
        prefix = [dict(frame=i, period=None, timestamp=None,
            ball_data={"x": None, "y": None, "z": None, "is_detected": None},
            possession={"player_id": None, "group": None}, player_data=[]) for i in range(120)]
        for row in self.rows: row["frame"] += 120
        self.rows = prefix + self.rows
        f, t = self.process()
        self.assertEqual(f.height, 132)
        self.assertEqual(t.height, 12*22)
        self.assertTrue(f["valid_snapshot"][-1])

    def test_unrepresentable_fit_nulls_both_components(self):
        for i, row in enumerate(self.rows):
            row["player_data"][0]["x"] = 1e308
        _, t = self.process()
        p = t.filter(pl.col("player_id") == 1)
        self.assertTrue(p["vx"].is_null().all())
        self.assertTrue(p["vy"].is_null().all())
        self.assertFalse(p["valid_velocity"].any())


if __name__ == "__main__":
    unittest.main()
