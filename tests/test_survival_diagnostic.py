"""Diagnostic selection/evaluation tests; no real data, files or plots required."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.inspect_survival import evaluate_diagnostic, select_target_indices
from src.models.pitch_control import PitchControlModel


class SurvivalDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.positions = np.array([[0., 0.], [1., 0.], [0., 1.], [2., 1.], [30., 0.]])

    def test_selects_distinct_crowded_isolated_far_targets(self):
        candidates = np.array([[.5, .5], [30., 1.], [-40., 40.]])
        indices = select_target_indices(self.positions, candidates)
        self.assertEqual(indices, [0, 1, 2])
        self.assertEqual(indices, select_target_indices(self.positions, candidates))

    def test_invalid_or_missing_nearby_candidates_are_reported(self):
        with self.assertRaises(ValueError):
            select_target_indices(self.positions, np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            select_target_indices(self.positions, np.full((3, 2), np.nan))
        with self.assertRaisesRegex(ValueError, "within 2.5"):
            select_target_indices(self.positions, np.array([[100., 100.], [110., 110.], [120., 120.]]))

    def test_evaluation_preserves_initial_bounds_monotonicity_and_metadata(self):
        snapshot = SimpleNamespace(
            positions=self.positions, velocities=np.zeros_like(self.positions),
            ball_position=np.zeros(2), player_ids=np.arange(1, 6),
            goalkeeper_mask=np.array([False, False, False, False, True]),
            pitch_length=100., pitch_width=80., match_id=1, period=1, frame=10,
            timestamp=None,
        )
        report, times, survival = evaluate_diagnostic(snapshot, PitchControlModel())
        self.assertEqual(survival.shape, (3, len(times)))
        np.testing.assert_array_equal(survival[:, 0], np.ones(3))
        self.assertTrue(np.isfinite(survival).all())
        self.assertTrue(((survival >= 0) & (survival <= 1)).all())
        self.assertTrue((np.diff(survival, axis=-1) <= 0).all())
        isolated = report["selections"][1]
        self.assertEqual(isolated["nearest_player_id"], 5)
        self.assertTrue(isolated["nearest_is_goalkeeper"])
        self.assertLessEqual(isolated["nearest_player_distance_m"], 2.5)
        self.assertGreater(isolated["second_nearest_distance_m"], 20.)
        self.assertEqual(report["relative_times_s"], times.tolist())
        self.assertEqual(report["survival"], survival.tolist())

    def test_unequal_rates_require_explicit_team_choice(self):
        model = replace(PitchControlModel(), defenders_control_rate=8.6)
        with self.assertRaisesRegex(ValueError, "explicit attacking team"):
            evaluate_diagnostic(None, model)


if __name__ == "__main__":
    unittest.main()
