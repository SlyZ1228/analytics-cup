"""Provider-independent arrays -> pitch control -> defensive fragility.

Run from the checkout root: python -B -m examples.synthetic_demo
Metres and metres/second, all arrays in one centred coordinate system.
No provider input, file output, network, plotting or role inference.
"""
from pathlib import Path
import sys

# Also support `python examples/synthetic_demo.py` from an uninstalled checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.models import pitch_control as pc, fragility as fg


def main():
    # Original invented geometry: rows 0..3 defend; rows 4..7 attack.
    # Row indices are array positions, while IDs are stable external identities.
    ids = np.array([101, 102, 103, 104, 201, 202, 203, 204])
    positions = np.array([[-48., 0.], [-22., -12.], [-18., 3.], [-24., 17.],
                          [48., 0.], [-9., -8.], [-12., 8.], [8., 20.]])
    velocities = np.array([[0., 0.], [1., 0.], [.5, -.2], [0., -1.],
                           [0., 0.], [-1., .2], [-.5, 0.], [-1., -.5]])
    ball = np.array([-10., 2.])
    defending = np.array([True] * 4 + [False] * 4)
    keepers = np.array([True, False, False, False, True, False, False, False])
    # x varies fastest in grid.targets; reshape a G-vector with grid.shape.
    grid = pc.init_grid(105., 68., 10.)
    model = pc.PitchControlModel(integration_step=.01, integration_horizon=10.)
    baseline = pc.calculate_pitch_control(positions, velocities, ball, grid.targets,
                                          np.full(8, 4.3), model,
                                          store_cumulative_hazards=True)
    removal = fg.calculate_individual_criticality(baseline.cumulative_hazards,
                                                baseline.individual_control, defending, keepers)
    weights = fg.ball_proximity_weights(grid.targets, ball, bandwidth=15.)
    summary = fg.aggregate_spatial_fragility(removal, baseline.individual_control, weights)
    np.testing.assert_allclose(baseline.individual_control.sum(axis=0) + baseline.residual, 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(removal.individual_criticality,
        removal.baseline_defensive_control - removal.removed_defensive_control, atol=1e-12, rtol=0)
    own = baseline.individual_control[removal.defender_indices]
    if not (np.all(removal.individual_criticality >= -1e-12) and np.all(removal.individual_criticality <= own + 1e-12)):
        raise AssertionError("Criticality bounds failed")
    if not (summary.local_worst_case_control <= summary.global_worst_case_control + 1e-12 <= summary.defensive_control + 2e-12):
        raise AssertionError("Worst-case ordering failed")
    # Undefined ratios remain NaN rather than being silently made zero.
    undefined = fg.calculate_replacement_capacity(np.array([0.]), np.array([0.]))
    if not np.isnan(undefined[0]):
        raise AssertionError("Undefined replacement must be NaN")
    print(f"Players/targets: {baseline.individual_control.shape}; candidates: {ids[removal.defender_indices].tolist()}")
    print(f"Weighted defensive control: {summary.defensive_control:.6f}")
    print(f"Mean local fragility: {summary.mean_local_fragility:.6f}; max individual: {summary.max_individual_criticality:.6f}")
    print(f"Worst-case local/global: {summary.local_worst_case_control:.6f} / {summary.global_worst_case_control:.6f}")
    print("player       J         I         B         R")
    for i, pid in enumerate(ids[removal.defender_indices]):
        print(f"{pid:6d} {summary.individual_control[i]:9.6f} {summary.individual_criticality[i]:9.6f} "
              f"{summary.absorbed_control[i]:9.6f} {summary.replacement_capacity[i]:9.6f}")
    print("Probability, removal, bounds, ratio and ordering checks passed.")


if __name__ == "__main__":
    main()
