"""Defensive dependence under fixed competing-control hazards.

Axes: original players N, eligible outfield candidates M, spatial targets G,
relative times K. Grouped team axis is 0=attack, 1=defense. Positions/targets
are handled upstream; all probability arrays must share rows, target order,
parameters, time origin and horizon. Numeric inputs are promoted to Float64
before arithmetic; masks remain Boolean and candidate mappings signed integers.
Probability identities use absolute tolerance 1e-12, rtol=0, without clipping.

Criticality is absolute lost team control, absorption is the amount covered by
other defenders, and replacement is their ratio to own baseline control. Include
keepers in baseline, exclude them as removal candidates. Retain uncontrolled
mass. These are model perturbations without tactical adaptation or causal claims.
The fast criticality path checks bounds and mass, not complete provenance. Use
validate_baseline_consistency for independent p/H arrays; even that check cannot
certify external frame identity. Usual calls must consume one coherent baseline.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

import src.models.pitch_control as pc


_PROBABILITY_ATOL = 1e-12


def _numeric(value, name, ranks=None):
    try:
        rank = np.asarray(value).ndim
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonempty real numeric array") from exc
    result = pc._array(value, name, (None,) * rank)
    if (rank < 1 if ranks is None else rank not in ranks):
        expected = "at least 1" if ranks is None else ranks
        raise ValueError(f"{name} expected rank {expected}, got shape {result.shape}")
    return result


def _probabilities(value, name, shape):
    result = pc._array(value, name, shape)
    _probability_bounds(result, name)
    return result


def _probability_bounds(value, name):
    if value.min() < -_PROBABILITY_ATOL or value.max() > 1 + _PROBABILITY_ATOL:
        raise ValueError(f"{name} must be in [0, 1] within atol=1e-12; got range [{value.min()}, {value.max()}]")


def _at_most(left, right, name):
    if np.any(left > right + _PROBABILITY_ATOL):
        raise ValueError(f"{name} violates its probability bound (atol=1e-12)")


def _mask(value, name, n):
    if np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)):
        raise ValueError(f"{name} must not contain masked membership values")
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != (n,):
        raise ValueError(f"{name} must be a Boolean array of shape ({n},), got {mask.shape} and {mask.dtype}")
    return mask


def _threshold(value, name):
    threshold = pc._scalar(value, name)
    if threshold > 1:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return threshold


def _indices(value, m, n=None):
    pc._reject_nested_bool(value, "defender_indices")
    indices = np.asarray(value)
    if indices.dtype.kind != "i":
        raise TypeError(f"defender_indices must have signed integer dtype, got {indices.dtype}")
    if indices.shape != (m,) or m == 0:
        raise ValueError(f"defender_indices expected nonempty shape ({m},), got {indices.shape}")
    if indices.min() < 0 or np.unique(indices).size != m:
        raise ValueError("defender_indices must be nonnegative and unique")
    if n is not None and indices.max() >= n:
        raise ValueError(f"defender_indices must refer to original rows below N={n}")
    return indices


def _loss_inputs(individual_control, individual_criticality):
    p = _numeric(individual_control, "individual_control", (1, 2))
    _probability_bounds(p, "individual_control")
    C = _probabilities(individual_criticality, "individual_criticality", p.shape)
    _at_most(C, p, "individual_criticality <= individual_control")
    return p, C


def _baseline_residual(H):
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        residual = np.exp(-H[:, :, -1].sum(axis=0))
    return pc._finite_result(residual, "baseline residual")


def _weights(value, g):
    weights = pc._array(value, "weights", (g,))
    pc._nonnegative(weights, "weights")
    with np.errstate(over="raise", invalid="raise"):
        total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("weights must have a positive finite sum")
    return weights


def _remove_defender_validated(cumulative_hazards, defending_mask, defender_idx):
    """Direct-sum removal after validation; also used by the validated loop."""
    remaining_defenders = defending_mask.copy()
    remaining_defenders[defender_idx] = False
    # Keep the original attacker mask: the removed defender must not become an attacker.
    with np.errstate(over="raise", invalid="raise"):
        attacking = cumulative_hazards[~defending_mask].sum(axis=0)
        defending = cumulative_hazards[remaining_defenders].sum(axis=0)
        result = np.stack([attacking, defending], axis=0)
    return pc._finite_result(result, "removed team hazards")


@dataclass
class DefensiveCriticalityResult:
    """Candidate-aligned finite-horizon fixed-hazard defender-removal surfaces.

    M denotes eligible outfield defenders, not all N baseline players. Baseline
    defense retains the goalkeeper. This mutable container carries no provenance
    token; the caller must keep p/H/masks/targets/parameters aligned.
    """

    defender_indices: (
        NDArray  # (M,) signed original player rows; keeper candidates excluded.
    )
    baseline_defensive_control: (
        NDArray  # (G,) baseline P_D, including defending keeper.
    )
    individual_criticality: (
        NDArray  # (M,G) absolute fixed-hazard team loss C_j, not p_j.
    )
    removed_defensive_control: (
        NDArray  # (M,G) remaining P_D for each candidate removal.
    )
    removal_residual: NDArray  # (M,G) uncontrolled mass after each removal at U.


@dataclass
class SpatialFragilityResult:
    """Spatial summaries under one common nonnegative target emphasis measure.

    Individual arrays use the same M candidate rows as defender_indices. Absolute
    losses are probability amounts (0.20 means 20 percentage points). Local worst
    removal may vary by location; the global measure removes one fixed defender.
    These describe model dependence, not causal effects or calibrated robustness.
    """

    defender_indices: (
        NDArray  # (M,) original row mapping for all individual summary arrays.
    )

    # Individual-level metrics
    individual_control: NDArray  # (M,) J_j = weighted own first-control probability.
    individual_criticality: (
        NDArray  # (M,) I_j = weighted absolute defensive criticality.
    )
    absorbed_control: NDArray  # (M,) B_j = J_j-I_j, absolute teammate absorption.
    replacement_capacity: (
        NDArray  # (M,) B_j/J_j; NaN below aggregate denominator cutoff.
    )

    # Team-level metrics
    defensive_control: float  # P_w; weighted baseline defense, keeper included.
    mean_local_fragility: (
        float  # F_bar; weighted pointwise max, varying removal across space.
    )
    max_individual_criticality: (
        float  # F_max; max weighted C, one fixed removal across space.
    )
    critical_defender_idx: (
        int  # Original maximizing player row; -1 below loss threshold.
    )
    dependency_concentration: (
        float  # Q=F_max/F_bar, NaN near zero; not a diversity index.
    )
    local_worst_case_control: float  # P_w-F_bar; target-wise worst-removal coverage.
    global_worst_case_control: (
        float  # P_w-F_max; worst one fixed-player removal coverage.
    )


def _spatial_inputs(result, individual_control):
    if not isinstance(result, DefensiveCriticalityResult):
        raise TypeError("criticality_result must be a DefensiveCriticalityResult")
    C = _numeric(result.individual_criticality, "individual_criticality", (2,))
    _probability_bounds(C, "individual_criticality")
    m, g = C.shape
    all_p = _probabilities(individual_control, "individual_control", (None, g))
    indices = _indices(result.defender_indices, m, all_p.shape[0])
    p = all_p[indices]
    _at_most(C, p, "individual_criticality <= mapped own control")
    P_D = _probabilities(result.baseline_defensive_control, "baseline_defensive_control", (g,))
    removed = _probabilities(result.removed_defensive_control, "removed_defensive_control", (m, g))
    residual = _probabilities(result.removal_residual, "removal_residual", (m, g))
    if not np.allclose(C, P_D[None, :] - removed, atol=_PROBABILITY_ATOL, rtol=0):
        raise ValueError("individual_criticality must equal baseline_defensive_control - removed_defensive_control (atol=1e-12)")
    total_p = all_p.sum(axis=0)
    _probability_bounds(total_p, "total baseline control")
    _at_most(p.sum(axis=0), P_D, "candidate control <= baseline defense")
    _at_most(P_D, total_p, "baseline defense <= total baseline control")
    _at_most(removed, P_D[None, :], "removed defense <= baseline defense")
    _at_most(1 - total_p[None, :], residual, "baseline residual <= removal residual")
    _at_most(removed + residual, 1, "removed defense + residual <= 1")
    _at_most((total_p - P_D)[None, :], 1 - removed - residual, "baseline attack <= removed attack")
    return p, indices, C, P_D


def aggregate_team_hazards(
    cumulative_hazards: NDArray,
    defending_mask: NDArray,
) -> NDArray:
    """Sum player H by team, retaining attack-first/defense-second ordering.

    Parameters
    ----------
    cumulative_hazards : ndarray, shape (N,G,K)
        Aligned Float64 finite nonnegative nondecreasing integrated hazards.
    defending_mask : ndarray, shape (N,), dtype bool
        True for every defender, including the defending goalkeeper; false for attack.
        Boolean dtype/exact length are explicitly checked.

    Returns
    -------
    ndarray, shape (2,G,K)
        Axis 0: 0=attack, 1=defense. Integrated hazards remain dimensionless.

    Notes
    -----
    Grouping before interval allocation agrees with summing the corresponding
    individual incidence afterward on the same grid, up to summation roundoff.
    H domains/shapes are validated; late/single-time H queries are allowed.
    Empty team membership yields a zero surface without dropping the team axis.
    """
    cumulative_hazards = pc._cumulative(cumulative_hazards)
    mask = _mask(defending_mask, "defending_mask", cumulative_hazards.shape[0])
    with np.errstate(over="raise", invalid="raise"):
        attacking = cumulative_hazards[~mask].sum(axis=0)
        defending = cumulative_hazards[mask].sum(axis=0)
        result = np.stack([attacking, defending], axis=0)
    return pc._finite_result(result, "team hazards")


def remove_defender(
    cumulative_hazards: NDArray, defending_mask: NDArray, defender_idx: int | np.int64
):
    """Remove one original defensive cause while holding all others fixed.

    Parameters
    ----------
    cumulative_hazards : ndarray, shape (N,G,K)
        Baseline Float64 integrated hazards in original player order.
    defending_mask : ndarray, shape (N,), dtype bool
        Original Boolean team membership; must align with H.
    defender_idx : int or numpy integer scalar
        Original player-row index, not candidate row, provider ID or shirt number.
        Type, bounds and defensive membership are explicitly checked.

    Returns
    -------
    ndarray, shape (2,G,K)
        0=unchanged attack, 1=sum of remaining defenders. Removed player belongs
        to neither group. Original H and mask are not mutated.

    Notes
    -----
    Sums remaining hazards directly rather than subtracting a player from a
    large total. The original attacking mask must stay fixed when a defender is
    excluded. Generic helper can remove a keeper; candidate policy is upstream.
    This does not simulate teammates adapting or identify a causal removal effect.
    """
    cumulative_hazards = pc._cumulative(cumulative_hazards)
    defending_mask = _mask(defending_mask, "defending_mask", cumulative_hazards.shape[0])
    if isinstance(defender_idx, (bool, np.bool_)) or not isinstance(defender_idx, (int, np.integer)):
        raise TypeError(f"defender_idx must be an integer scalar, got {type(defender_idx).__name__}")
    defender_idx = int(defender_idx)
    if defender_idx < 0 or defender_idx >= defending_mask.shape[0]:
        raise IndexError(
            f"Defender index out of bounds: index {defender_idx} not in ndarray dimension size {defending_mask.shape[0]}"
        )
    if defending_mask[defender_idx] != True:
        raise ValueError(
            "Defender index does not refer to a defender, refers to attacker. Make sure the index passed is of a defender"
        )

    return _remove_defender_validated(cumulative_hazards, defending_mask, defender_idx)


def validate_baseline_consistency(cumulative_hazards: NDArray, individual_control: NDArray) -> None:
    """Opt-in same-grid numerical check for independently supplied baseline p/H.

    H must be nonempty (N,G,K), finite/nonnegative/nondecreasing, K>=2 with
    zero origin; p must be finite (N,G) probabilities. Reintegrates H/S and
    rejects elementwise differences above atol=1e-12, rtol=0. Returns None.
    This detects many same-mass row/target mixups, but cannot certify external
    frame identity or distinguish numerically identical competitions.
    Ordinary criticality calls only perform the cheaper bounds/mass check.
    """
    H = pc._cumulative(cumulative_hazards, integration=True)
    p = _probabilities(individual_control, "individual_control", H.shape[:2])
    expected = pc.integrate_control(H, pc.survival_function(H))
    if not np.allclose(p, expected, atol=_PROBABILITY_ATOL, rtol=0):
        raise ValueError("individual_control does not match same-grid integration of cumulative_hazards (atol=1e-12)")


def calculate_individual_criticality(
    cumulative_hazards: NDArray,
    individual_control: NDArray,
    defending_mask: NDArray,
    goalkeeper_mask: NDArray,
):
    """Absolute defensive-control loss for each eligible fixed-hazard removal.

    Parameters
    ----------
    cumulative_hazards : ndarray, shape (N,G,K)
        All-player baseline H, dimensionless, starting at zero; includes keepers.
    individual_control : ndarray, shape (N,G)
        Baseline incidence computed from exactly this H and time grid. Matching
        geometry, rates, target order and horizon are caller preconditions.
    defending_mask, goalkeeper_mask : ndarray, shape (N,), dtype bool
        Original aligned team/role masks. Candidates are defending AND not keeper;
        both keepers remain in baseline, defending keeper in every removal.

    Returns
    -------
    DefensiveCriticalityResult
        Candidate indices in ascending original-row order; C=P_D-P_D_without_j,
        removed P_D and residual all (M,G), baseline P_D (G,). C is an absolute
        loss, not the removed player's own probability or a relative percentage.

    Notes
    -----
    Shapes, masks, probability bounds and per-target baseline mass are checked;
    both teams and at least one outfield defender must be represented. p/H must
    come from one coherent PitchControlResult with the same order/configuration.
    Cheap mass checks do not prove provenance; use validate_baseline_consistency
    for independent arrays. Remaining hazards/eligibility are fixed. Results use
    atol=1e-12 probability checks, retain negligible roundoff and never clip.
    """
    cumulative_hazards = pc._cumulative(cumulative_hazards, integration=True)
    n_players, n_targets, _ = cumulative_hazards.shape
    individual_control = _probabilities(individual_control, "individual_control", (n_players, n_targets))
    defending_mask = _mask(defending_mask, "defending_mask", n_players)
    goalkeeper_mask = _mask(goalkeeper_mask, "goalkeeper_mask", n_players)
    if not defending_mask.any() or not (~defending_mask).any():
        raise ValueError("individual criticality requires both attacking and defending players")
    baseline_residual = _baseline_residual(cumulative_hazards)
    if not np.allclose(individual_control.sum(axis=0) + baseline_residual, 1, atol=_PROBABILITY_ATOL, rtol=0):
        raise ValueError("individual_control must conserve baseline probability with cumulative_hazards (atol=1e-12)")
    # Exclude keepers from candidates only; retain their hazards in baseline/removals.
    removal_mask = defending_mask & ~goalkeeper_mask
    # Candidate row i maps to original player row defender_indices[i], not a provider ID.
    defender_indices = np.flatnonzero(removal_mask)
    if defender_indices.size == 0:
        raise ValueError("individual criticality requires at least one eligible outfield defender")
    baseline_defensive_control = individual_control[defending_mask].sum(axis=0)
    _probability_bounds(baseline_defensive_control, "baseline_defensive_control")

    n_candidates = len(defender_indices)
    n_targets = individual_control.shape[1]
    criticality = np.empty(
        (n_candidates, n_targets),
        dtype=np.float64,
    )
    removed_defensive_control = np.empty_like(criticality)
    removal_residual = np.empty_like(criticality)
    for i, d_idx in enumerate(defender_indices):
        # Validate the original H/masks once; retain all pitch-control public checks.
        hazards_sub = _remove_defender_validated(cumulative_hazards, defending_mask, d_idx)
        surv = pc.survival_function(hazards_sub)
        # Grouped cause axis is [attack, defense]; integrate the remaining defensive cause.
        ind_removed_team_control = pc.integrate_control(hazards_sub, surv)[1]
        crit = baseline_defensive_control - ind_removed_team_control
        criticality[i] = crit
        removed_defensive_control[i] = ind_removed_team_control
        # Loss can increase uncontrolled mass as well as opponent control at finite U.
        removal_residual[i] = surv[:, -1]

    _probabilities(criticality, "computed individual_criticality", (n_candidates, n_targets))
    _at_most(criticality, individual_control[defender_indices], "individual_criticality <= own control")
    _probabilities(removed_defensive_control, "computed removed_defensive_control", criticality.shape)
    _at_most(removed_defensive_control, baseline_defensive_control[None, :], "removed defense <= baseline defense")
    _probabilities(removal_residual, "computed removal_residual", criticality.shape)
    _at_most(baseline_residual[None, :], removal_residual, "baseline residual <= removal residual")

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
    """Absolute removed-player control absorbed by remaining defenders.

    Parameters
    ----------
    individual_control, individual_criticality : ndarray, identical shape
        Candidate-aligned p_j and C_j, either (M,G) pointwise or (M,) weighted.
        Finite real probability amounts with 0<=C<=p within atol=1e-12;
        exact shapes/rank and Float64 promotion are enforced.

    Returns
    -------
    ndarray, same shape
        B=p-C, an absolute probability amount; negligible roundoff is not clipped.

    Notes
    -----
    Under fixed hazards this equals the summed gains of other defenders, not
    opponent gains. Valid finite-horizon criticality also includes extra residual.
    """
    individual_control, individual_criticality = _loss_inputs(individual_control, individual_criticality)
    return individual_control - individual_criticality


def calculate_replacement_capacity(
    individual_control: NDArray,
    individual_criticality: NDArray,
    min_control: float = 0.01,
) -> NDArray:
    """Fraction of own baseline control absorbed by defensive teammates.

    Parameters
    ----------
    individual_control, individual_criticality : array_like, identical shape
        Candidate p and C, (M,G) or (M,). Require coherent 0<=C<=p.
    min_control : float, default 0.01
        Finite real cutoff in (0,1], included at equality. Spatial wrapper
        defaults to 1e-6; Boolean and array-valued scalars are rejected.

    Returns
    -------
    ndarray, same shape
        R=(p-C)/p where p>=min_control; NaN otherwise. Intended valid range [0,1]
        is checked with denominator-propagated probability roundoff tolerance.

    Notes
    -----
    Threshold is provisional, not a certified numerical tolerance. Absolute C
    errors are amplified by 1/p. Supported numeric inputs are promoted before
    arithmetic; the Float64 output workspace can represent undefined ratios as NaN.
    For spatial summaries feed weighted p/C, not masked pointwise ratios.
    """
    individual_control, individual_criticality = _loss_inputs(individual_control, individual_criticality)
    min_control = _threshold(min_control, "min_control")
    absorbed_control = calculate_absorbed_control(
        individual_control,
        individual_criticality,
    )

    # Mask only unreliable denominators; NaN means undefined, not zero replacement.
    valid = individual_control >= min_control

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = np.divide(
            absorbed_control,
            individual_control,
            out=np.full_like(individual_control, np.nan),
            where=valid,
        )
    if valid.any():
        pc._finite_result(result[valid], "replacement capacity")
        # Check in probability units: equivalent to atol/p, without overflowing
        # that tolerance for an explicitly requested subnormal denominator.
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            reconstructed = result[valid] * individual_control[valid]
            allowance = _PROBABILITY_ATOL + 8 * np.finfo(np.float64).eps * np.maximum(
                individual_control[valid], np.abs(reconstructed)
            )
        if np.any(reconstructed < -allowance) or np.any(reconstructed > individual_control[valid] + allowance):
            raise ValueError("replacement capacity violates denominator-propagated bounds")
    return result


def calculate_local_fragility(
    individual_criticality: NDArray,
) -> NDArray:
    """Largest pointwise defensive loss among eligible outfield removals.

    Parameters
    ----------
    individual_criticality : ndarray, shape (M,G)
        Candidate C surfaces; M>0 and finite coherent values are preconditions.

    Returns
    -------
    ndarray, shape (G,)
        F=max_candidates C, absolute probability loss. Low F alone does not
        establish strong defense; inspect baseline P_D alongside it.

    Notes
    -----
    The maximizing candidate may differ across targets. Empty axes, wrong rank,
    nonfinite values and material probability-bound violations are rejected.
    """
    individual_criticality = _numeric(individual_criticality, "individual_criticality", (2,))
    _probability_bounds(individual_criticality, "individual_criticality")
    return individual_criticality.max(axis=0)


def identify_critical_defenders(
    individual_criticality: NDArray,
    defender_indices: NDArray,
    min_criticality: float = 1e-6,
) -> NDArray:
    """Map each local criticality maximum to an original player-row index.

    Parameters
    ----------
    individual_criticality : ndarray, shape (M,G)
        Finite candidate C, M>0.
    defender_indices : signed integer ndarray, shape (M,)
        Unique original row mapping aligned with C; not provider IDs/shirt numbers.
    min_criticality : float, default 1e-6
        Finite real loss threshold in (0,1]; equality is included.

    Returns
    -------
    ndarray, shape (G,)
        Original maximizing index where F>=cutoff, otherwise signed sentinel -1.
        Exact ties select first candidate occurrence; near ties can be unstable.

    Notes
    -----
    Mapping dtype/shape/uniqueness/nonnegativity and threshold/domain are checked.
    N is unavailable here: caller must ensure original indices are below N.
    Identity changes need a top-two margin/precision check;
    the threshold is not a calibrated tactical or numerical significance test.
    """
    individual_criticality = _numeric(individual_criticality, "individual_criticality", (2,))
    _probability_bounds(individual_criticality, "individual_criticality")
    defender_indices = _indices(defender_indices, individual_criticality.shape[0])
    min_criticality = _threshold(min_criticality, "min_criticality")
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
    """Remaining local defensive control under the worst eligible removal.

    Parameters
    ----------
    baseline_defensive_control, local_fragility : ndarray, shape (G,)
        Coherent P_D and F, absolute probabilities on identical targets.

    Returns
    -------
    ndarray, shape (G,)
        W=P_D-F=min_j P_D_without_j. Shapes and 0<=F<=P_D are checked
        within probability roundoff tolerance; values are not clipped.

    Notes
    -----
    This surface can choose a different removed player at each target; it does
    not describe one feasible single-player removal across the entire pitch.
    """
    baseline_defensive_control = _probabilities(baseline_defensive_control, "baseline_defensive_control", (None,))
    local_fragility = _probabilities(local_fragility, "local_fragility", baseline_defensive_control.shape)
    _at_most(local_fragility, baseline_defensive_control, "local_fragility <= baseline defense")
    return baseline_defensive_control - local_fragility


def uniform_weights(targets: NDArray) -> NDArray:
    """Give each equal-area target cell the same spatial emphasis.

    Parameters
    ----------
    targets : ndarray, shape (G,2)
        Finite nonempty metric target coordinates; exact shape is validated.

    Returns
    -------
    ndarray, shape (G,), dtype float64
        Ones, unnormalized.

    Notes
    -----
    Equal-area cells make this an area average. These weights are not pass
    probabilities or a model of observed event frequency.
    """
    targets = pc._array(targets, "targets", (None, 2))
    return np.ones(len(targets), dtype=np.float64)


def ball_proximity_weights(
    targets: NDArray,
    ball_position: NDArray,
    bandwidth: float = 15.0,
) -> NDArray:
    """Gaussian spatial emphasis around the ball location.

    Parameters
    ----------
    targets : ndarray, shape (G,2)
        Finite target coordinates in metres; aligned with surface columns.
    ball_position : ndarray, shape (2,)
        Ball in the same coordinate frame, metres.
    bandwidth : float, default 15
        Finite positive length scale ell, metres; 10/20 m for sensitivity.

    Returns
    -------
    ndarray, shape (G,)
        Unnormalized exp(-distance^2/(2*ell^2)), nonnegative for valid inputs.

    Notes
    -----
    Geometry/bandwidth are validated and promoted before squared distances.
    Nonrepresentable intermediates fail; ordinary exponential tail underflow is
    allowed. All-zero weights must not subsequently be used for aggregation.
    Moving the centre changes spatial emphasis. Even fixed onset weights do not
    hold ball travel times fixed when the modeled ball itself subsequently moves.
    """
    targets = pc._array(targets, "targets", (None, 2))
    ball_position = pc._array(ball_position, "ball_position", (2,))
    bandwidth = pc._scalar(bandwidth, "bandwidth")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            denominator = 2 * bandwidth**2
        except OverflowError as exc:
            raise FloatingPointError("bandwidth squared is not representable") from exc
        if not np.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError("Gaussian denominator must be finite, positive and representable")
        sq_d = ((targets[:, 0] - ball_position[0]) ** 2) + (
            (targets[:, 1] - ball_position[1]) ** 2
        )
        result = np.exp(-sq_d / (2 * bandwidth**2))
    return pc._finite_result(result, "ball_proximity_weights")


def spatial_average(
    surface: NDArray,
    weights: NDArray,
) -> NDArray | np.float64:
    """Weighted average over the final target axis.

    Parameters
    ----------
    surface : ndarray, shape (...,G)
        One or more aligned target surfaces, not a player/time axis reduction.
    weights : ndarray, shape (G,)
        Finite nonnegative emphasis with positive finite sum, exact shape (G,).

    Returns
    -------
    ndarray or numpy.float64, shape (...,)
        sum_g(w_g*X_g)/sum_g(w_g), preserving earlier axes.

    Notes
    -----
    On an equal-area grid this is a normalized area emphasis average; on
    unequal-area cells the caller must incorporate area into weights. Positive
    rescaling leaves the result unchanged. Wrong shapes, nonfinite/negative weights,
    zero totals and nonfinite outputs are rejected. No pass-frequency interpretation
    is implied; the ordinary final-axis np.average algorithm is retained.
    """
    surface = _numeric(surface, "surface")
    weights = _weights(weights, surface.shape[-1])
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = np.average(surface, axis=-1, weights=weights)
    return pc._finite_result(result, "spatial_average")


def aggregate_spatial_fragility(
    criticality_result: DefensiveCriticalityResult,
    individual_control: NDArray,
    weights: NDArray,
    min_control: float = 1e-6,
    min_criticality: float = 1e-6,
) -> SpatialFragilityResult:
    """Aggregate candidate losses and local/global worst-removal coverage.

    Parameters
    ----------
    criticality_result : DefensiveCriticalityResult
        Coherent candidate-aligned C/P_D/removal surfaces from the same baseline.
    individual_control : ndarray, shape (N,G)
        Original all-player p; selected using result.defender_indices, not IDs.
    weights : ndarray, shape (G,)
        Common finite nonnegative emphasis, positive sum, same target order/frame.
    min_control : float, default 1e-6
        Denominator threshold for weighted J; included at equality.
    min_criticality : float, default 1e-6
        Identity cutoff for F_max and denominator cutoff for F_bar; inclusive.

    Returns
    -------
    SpatialFragilityResult
        J=average(p), I=average(C), B=J-I, R=B/J (NaN below cutoff),
        P=average(P_D), F_bar=average(max_j C), F_max=max_j average(C),
        Q=F_max/F_bar, W_local=P-F_bar, W_global=P-F_max, original critical index.
        Individual arrays (M,), team summaries scalars. Undefined Q is NaN.

    Notes
    -----
    Max then average can select a different removal at every target; average
    then max removes one fixed defender. Thus 0<=F_max<=F_bar<=P for valid C, and
    1/M<=Q<=1 when defined. R is a ratio of weighted amounts, not the mean of
    pointwise ratios; no pointwise .01 mask is applied. Exact ties select first
    candidate. Shapes, domains, mappings and result identities are validated;
    external baseline provenance remains the caller's responsibility. No clipping.
    Keep baseline P alongside losses: low fragility may reflect little control to
    lose, and model-based removal is not a causal intervention estimate.
    """
    p, indices, C, P_D = _spatial_inputs(criticality_result, individual_control)
    weights = _weights(weights, C.shape[1])
    min_control = _threshold(min_control, "min_control")
    min_criticality = _threshold(min_criticality, "min_criticality")

    # Individual-level spatial aggregation
    weighted_control = spatial_average(p, weights)
    weighted_criticality = spatial_average(C, weights)

    weighted_absorbed = calculate_absorbed_control(
        weighted_control,
        weighted_criticality,
    )

    # Form the ratio after averaging p/C; pointwise denominator masks would change the estimand.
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

    # max then average permits the worst removed defender to vary by target.
    mean_local_fragility = spatial_average(
        calculate_local_fragility(C),
        weights,
    )

    # Worst-case single-player removal
    # average then max chooses one fixed player for a spatial removal experiment.
    max_individual_criticality = weighted_criticality.max()

    critical_player_idx = (
        int(indices[weighted_criticality.argmax()])
        if max_individual_criticality >= min_criticality
        else -1
    )

    # Structural dependency concentration
    # Compare one-player spatial loss to the sum of location-specific worst losses,
    # not the number of defenders or general diversity.
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        dependency_concentration = (
            max_individual_criticality / mean_local_fragility
            if mean_local_fragility >= min_criticality
            else np.nan
        )

    # Robustness metrics
    local_worst_case_control = weighted_defensive_control - mean_local_fragility

    global_worst_case_control = weighted_defensive_control - max_individual_criticality

    _at_most(max_individual_criticality, mean_local_fragility, "F_max <= F_bar")
    _at_most(mean_local_fragility, weighted_defensive_control, "F_bar <= weighted defense")
    _probability_bounds(np.array([weighted_defensive_control, mean_local_fragility,
                                 max_individual_criticality, local_worst_case_control,
                                 global_worst_case_control]), "spatial team probabilities")
    if mean_local_fragility >= min_criticality:
        pc._finite_result(dependency_concentration, "dependency concentration")
        reconstructed = dependency_concentration * mean_local_fragility
        allowance = 2 * _PROBABILITY_ATOL + 8 * np.finfo(np.float64).eps * max(
            abs(reconstructed), mean_local_fragility
        )
        if reconstructed < mean_local_fragility / len(indices) - allowance or reconstructed > mean_local_fragility + allowance:
            raise ValueError("dependency concentration violates propagated probability bounds")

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
