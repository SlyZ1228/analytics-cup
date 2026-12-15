from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class DefensiveCriticalityResult:
    defender_indices: NDArray
    baseline_defensive_control: NDArray
    individual_criticality: NDArray
    removed_defensive_control: NDArray
    removal_residual: NDArray


@dataclass
class SpatialFragilityResult:
    defender_indices: NDArray

    # Individual-level metrics
    individual_control: NDArray
    individual_criticality: NDArray
    absorbed_control: NDArray
    replacement_capacity: NDArray

    # Team-level metrics
    defensive_control: float
    mean_local_fragility: float
    max_individual_criticality: float
    critical_defender_idx: int
    dependency_concentration: float
    local_worst_case_control: float
    global_worst_case_control: float


def aggregate_team_hazards(
    cumulative_hazards: NDArray,
    defending_mask: NDArray,
) -> NDArray:
    mask = np.asarray(defending_mask)
    if mask.dtype != np.bool_ or mask.shape != (cumulative_hazards.shape[0],):
        raise ValueError(
            f"defending_mask must be a 1D boolean array of length "
            f"{cumulative_hazards.shape[0]}, got shape {mask.shape} and dtype {mask.dtype}."
        )

    attacking = cumulative_hazards[~mask].sum(axis=0)
    defending = cumulative_hazards[mask].sum(axis=0)
    return np.stack([attacking, defending], axis=0)


def remove_defender(
    cumulative_hazards: NDArray, defending_mask: NDArray, defender_idx: int | np.int64
):
    # argument validation
    if type(defender_idx) != int and type(defender_idx) != np.int64:
        raise TypeError(
            f"Defender index is type {type(defender_idx)}; expected type int"
        )
    if defender_idx < 0 or defender_idx >= defending_mask.shape[0]:
        raise IndexError(
            f"Defender index out of bounds: index {defender_idx} not in ndarray dimension size {defending_mask.shape[0]}"
        )
    if defending_mask[defender_idx] != True:
        raise ValueError(
            "Defender index does not refer to a defender, refers to attacker. Make sure the index passed is of a defender"
        )

    remaining_defenders = defending_mask.copy()
    remaining_defenders[defender_idx] = False
    attacking = cumulative_hazards[~defending_mask].sum(axis=0)
    defending = cumulative_hazards[remaining_defenders].sum(axis=0)
    return np.stack([attacking, defending], axis=0)


def calculate_individual_criticality(
    cumulative_hazards: NDArray,
    individual_control: NDArray,
    defending_mask: NDArray,
    goalkeeper_mask: NDArray,
):
    removal_mask = defending_mask & ~goalkeeper_mask
    defender_indices = np.flatnonzero(removal_mask)
    baseline_defensive_control = individual_control[defending_mask].sum(axis=0)

    n_candidates = len(defender_indices)
    n_targets = individual_control.shape[1]
    criticality = np.empty(
        (n_candidates, n_targets),
        dtype=np.float64,
    )
    removed_defensive_control = np.empty_like(criticality)
    removal_residual = np.empty_like(criticality)
    for i, d_idx in enumerate(defender_indices):
        hazards_sub = remove_defender(cumulative_hazards, defending_mask, d_idx)
        surv = pc.survival_function(hazards_sub)
        ind_removed_team_control = pc.integrate_control(hazards_sub, surv)[1]
        crit = baseline_defensive_control - ind_removed_team_control
        criticality[i] = crit
        removed_defensive_control[i] = ind_removed_team_control
        removal_residual[i] = surv[:, -1]

    return DefensiveCriticalityResult(
        defender_indices=defender_indices,
        baseline_defensive_control=baseline_defensive_control,
        individual_criticality=criticality,
        removed_defensive_control=removed_defensive_control,
        removal_residual=removal_residual,
    )


def calculate_absorbed_control(
    individual_control: NDArray,
    individual_criticality: NDArray,
) -> NDArray:
    return individual_control - individual_criticality


def calculate_replacement_capacity(
    individual_control: NDArray,
    individual_criticality: NDArray,
    min_control: float = 0.01,
) -> NDArray:
    absorbed_control = calculate_absorbed_control(
        individual_control,
        individual_criticality,
    )

    valid = individual_control >= min_control

    return np.divide(
        absorbed_control,
        individual_control,
        out=np.full_like(individual_control, np.nan),
        where=valid,
    )


def calculate_local_fragility(
    individual_criticality: NDArray,
) -> NDArray:
    return individual_criticality.max(axis=0)


def identify_critical_defenders(
    individual_criticality: NDArray,
    defender_indices: NDArray,
    min_criticality: float = 1e-6,
) -> NDArray:
    critical_rows = individual_criticality.argmax(axis=0)
    indices = defender_indices[critical_rows]

    local_fragility = individual_criticality.max(axis=0)

    return np.where(
        local_fragility >= min_criticality,
        indices,
        -1,
    )


def calculate_worst_case_control(
    baseline_defensive_control: NDArray,
    local_fragility: NDArray,
) -> NDArray:
    return baseline_defensive_control - local_fragility


def uniform_weights(targets: NDArray) -> NDArray:
    return np.ones(len(targets), dtype=np.float64)


def ball_proximity_weights(
    targets: NDArray,
    ball_position: NDArray,
    bandwidth: float = 15.0,
) -> NDArray:
    sq_d = ((targets[:, 0] - ball_position[0]) ** 2) + (
        (targets[:, 1] - ball_position[1]) ** 2
    )
    return np.exp(-sq_d / (2 * bandwidth**2))


def spatial_average(
    surface: NDArray,
    weights: NDArray,
) -> NDArray | np.float64:
    return np.average(surface, axis=-1, weights=weights)


def aggregate_spatial_fragility(
    criticality_result: DefensiveCriticalityResult,
    individual_control: NDArray,
    weights: NDArray,
    min_control: float = 1e-6,
    min_criticality: float = 1e-6,
) -> SpatialFragilityResult:
    indices = criticality_result.defender_indices

    p = individual_control[indices]
    C = criticality_result.individual_criticality
    P_D = criticality_result.baseline_defensive_control

    # Individual-level spatial aggregation
    weighted_control = spatial_average(p, weights)
    weighted_criticality = spatial_average(C, weights)

    weighted_absorbed = calculate_absorbed_control(
        weighted_control,
        weighted_criticality,
    )

    weighted_replacement = calculate_replacement_capacity(
        weighted_control,
        weighted_criticality,
        min_control,
    )

    # Team-level spatial aggregation
    weighted_defensive_control = spatial_average(
        P_D,
        weights,
    )

    mean_local_fragility = spatial_average(
        calculate_local_fragility(C),
        weights,
    )

    # Worst-case single-player removal
    max_individual_criticality = weighted_criticality.max()

    critical_player_idx = (
        int(indices[weighted_criticality.argmax()])
        if max_individual_criticality >= min_criticality
        else -1
    )

    # Structural dependency concentration
    dependency_concentration = (
        max_individual_criticality / mean_local_fragility
        if mean_local_fragility >= min_criticality
        else np.nan
    )

    # Robustness metrics
    local_worst_case_control = weighted_defensive_control - mean_local_fragility

    global_worst_case_control = weighted_defensive_control - max_individual_criticality

    return SpatialFragilityResult(
        defender_indices=indices,
        individual_control=weighted_control,
        individual_criticality=weighted_criticality,
        absorbed_control=weighted_absorbed,
        replacement_capacity=weighted_replacement,
        defensive_control=float(weighted_defensive_control),
        mean_local_fragility=float(mean_local_fragility),
        max_individual_criticality=float(max_individual_criticality),
        critical_defender_idx=critical_player_idx,
        dependency_concentration=float(dependency_concentration),
        local_worst_case_control=float(local_worst_case_control),
        global_worst_case_control=float(global_worst_case_control),
    )


if __name__ == "__main__":
    #
    # frame = load_snapshot(match_id=1874553, period=2, frame=29152)
    # model = pc.PitchControlModel()
    # grid = pc.init_grid(frame.pitch_length, frame.pitch_width, model.gridpoint_spacing)
    # control_rates = np.full((len(frame.positions),), model.attackers_control_rate)
    # result = pc.calculate_pitch_control(
    #     frame.positions,
    #     frame.velocities,
    #     frame.ball_position,
    #     grid.targets,
    #     control_rates,
    #     model,
    #     store_cumulative_hazards=True,
    # )
    #
    # defending_mask = frame.team_ids == frame.home_team_id
    # team_hazards = aggregate_team_hazards(
    #     result.cumulative_hazards,
    #     defending_mask,
    # )
    #
    # team_survival = pc.survival_function(team_hazards)
    #
    # team_control = pc.integrate_control(
    #     team_hazards,
    #     team_survival,
    # )
    # print(team_control.shape)
    #
    # baseline_defensive_control = result.individual_control[defending_mask].sum(axis=0)
    #
    # baseline_attacking_control = result.individual_control[~defending_mask].sum(axis=0)
    #
    # defensive_error = np.abs(team_control[1] - baseline_defensive_control)
    #
    # attacking_error = np.abs(team_control[0] - baseline_attacking_control)
    #
    # print("Max defensive error:", defensive_error.max())
    # print("Max attacking error:", attacking_error.max())
    #
    # defending_mask = frame.team_ids == frame.home_team_id
    # candidate_mask = defending_mask & ~frame.goalkeeper_mask
    #
    # defender_idx = np.flatnonzero(candidate_mask)[0]
    # keep_mask = np.ones(
    #     len(frame.player_ids),
    #     dtype=bool,
    # )
    #
    # keep_mask[defender_idx] = False
    #
    # reference = pc.calculate_pitch_control(
    #     frame.positions[keep_mask],
    #     frame.velocities[keep_mask],
    #     frame.ball_position,
    #     grid.targets,
    #     control_rates[keep_mask],
    #     model,
    # )
    #
    # reference_defensive_control = reference.individual_control[
    #     defending_mask[keep_mask]
    # ].sum(axis=0)
    # removed_hazards = remove_defender(
    #     result.cumulative_hazards,
    #     defending_mask,
    #     int(defender_idx),
    # )
    #
    # removed_survival = pc.survival_function(removed_hazards)
    #
    # removed_team_control = pc.integrate_control(
    #     removed_hazards,
    #     removed_survival,
    # )
    #
    # removed_defensive_control = removed_team_control[1]
    #
    # error = np.abs(removed_defensive_control - reference_defensive_control)
    #
    # print("Max removal error:", error.max())
    # print("Mean removal error:", error.mean())
    # print("\n\n\n")

    import src.models.pitch_control as pc
    from src.data.snapshots import load_snapshot

    frame = load_snapshot(match_id=1874553, period=2, frame=29152)
    model = pc.PitchControlModel(integration_step=0.025)
    grid = pc.init_grid(frame.pitch_length, frame.pitch_width, model.gridpoint_spacing)
    control_rates = np.full((len(frame.positions),), model.attackers_control_rate)
    result = pc.calculate_pitch_control(
        frame.positions,
        frame.velocities,
        frame.ball_position,
        grid.targets,
        control_rates,
        model,
        store_cumulative_hazards=True,
    )

    defending_mask = frame.team_ids == frame.home_team_id

    fragility_result = calculate_individual_criticality(
        result.cumulative_hazards,
        result.individual_control,
        defending_mask,
        frame.goalkeeper_mask,
    )

    C = fragility_result.individual_criticality
    P_D = fragility_result.baseline_defensive_control
    p = result.individual_control[fragility_result.defender_indices]

    B = calculate_absorbed_control(p, C)
    R = calculate_replacement_capacity(p, C)
    F = calculate_local_fragility(C)

    critical_defenders = identify_critical_defenders(
        C,
        fragility_result.defender_indices,
    )

    W = calculate_worst_case_control(P_D, F)

    weighting_schemes = {
        "uniform": uniform_weights(grid.targets),
        "ball_10m": ball_proximity_weights(grid.targets, frame.ball_position, 10.0),
        "ball_15m": ball_proximity_weights(grid.targets, frame.ball_position, 15.0),
        "ball_20m": ball_proximity_weights(grid.targets, frame.ball_position, 20.0),
    }

    for name, weights in weighting_schemes.items():
        summary = aggregate_spatial_fragility(
            fragility_result,
            result.individual_control,
            weights,
        )

        print(f"\nWeighting scheme: {name}")
        print("Defensive control:", summary.defensive_control)
        print("Mean local fragility:", summary.mean_local_fragility)
        print("Max individual criticality:", summary.max_individual_criticality)
        print("Dependency concentration:", summary.dependency_concentration)
        print("Local worst-case control:", summary.local_worst_case_control)
        print("Global worst-case control:", summary.global_worst_case_control)

        idx = summary.critical_defender_idx

        if idx != -1:
            print("Critical player ID:", frame.player_ids[idx])
            print("Critical shirt number:", frame.shirt_numbers[idx])
        tol = 1e-12

        J = summary.individual_control
        I = summary.individual_criticality
        B = summary.absorbed_control
        R = summary.replacement_capacity

        P = summary.defensive_control
        F = summary.mean_local_fragility
        F_max = summary.max_individual_criticality
        Q = summary.dependency_concentration
        W_local = summary.local_worst_case_control
        W_global = summary.global_worst_case_control

        # Individual metric bounds
        assert np.all(I >= -tol)
        assert np.all(I <= J + tol)
        assert np.all(B >= -tol)
        assert np.all(B <= J + tol)

        np.testing.assert_allclose(B + I, J, atol=tol, rtol=0)

        # Replacement capacity
        valid = J >= 1e-6

        assert np.isnan(R[~valid]).all()
        assert np.isfinite(R[valid]).all()
        assert np.all(R[valid] >= -tol)
        assert np.all(R[valid] <= 1.0 + tol)

        # Team metric bounds
        assert -tol <= F_max <= F + tol
        assert F <= P + tol
        assert P <= 1.0 + tol

        # Dependency concentration
        if np.isfinite(Q):
            assert 1 / len(J) - tol <= Q <= 1.0 + tol

        # Robustness ordering
        assert W_local >= -tol
        assert W_local <= W_global + tol
        assert W_global <= P + tol

        # Independent removal equivalence
        weighted_removal_control = spatial_average(
            fragility_result.removed_defensive_control,
            weights,
        )

        np.testing.assert_allclose(
            W_global,
            weighted_removal_control.min(),
            atol=tol,
            rtol=0,
        )

        print("All spatial aggregation checks passed.")
