"""Provider-independent baseline control, with explicit Float64 input contracts.

Arrays accept real integer/floating NumPy arrays and numeric lists/tuples (no
bool, complex, strings, object arrays or masked missing values), promoted before arithmetic. Axes are
players N, targets G and relative times K; all axes must be nonempty. Inputs
are never repaired or mutated. Wrong types raise TypeError, invalid domains or
shapes ValueError, and unrepresentable arithmetic FloatingPointError.

Direct CDF/H queries allow one time or strictly increasing nonnegative times
after zero. Integrators require a zero origin and K >= 2. Array rates may be
zero. H/S consistency uses atol=rtol=1e-12; domains and monotonicity are strict.
Underflow to zero is valid. Grid sizes must be representable; callers remain
responsible for choosing grids that fit available memory.
"""

import math
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit


def _scalar(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a finite real scalar, got {type(value).__name__}"
        )
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"{name} must be representable as a finite Float64 scalar"
        ) from exc
    if not math.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        domain = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {domain}, got {value!r}")
    return result


def _reject_nested_bool(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must contain real numbers, not Boolean values")
    if np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)):
        raise ValueError(f"{name} must not contain masked/missing values")
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_nested_bool(item, name)


def _array(value, name, shape):
    # Existing Float64 arrays, including strided/read-only views, need no copy.
    _reject_nested_bool(value, name)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must have shape {shape}; invalid array-like input"
        ) from exc
    if raw.dtype.kind not in "iuf":
        raise TypeError(
            f"{name} must have real integer/floating dtype, got {raw.dtype}"
        )
    if raw.ndim != len(shape) or any(
        n == 0 or (s is not None and n != s) for n, s in zip(raw.shape, shape)
    ):
        raise ValueError(f"{name} expected nonempty shape {shape}, got {raw.shape}")
    with np.errstate(over="raise", invalid="raise"):
        result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _nonnegative(value, name):
    minimum = value.min()
    if minimum < 0:
        raise ValueError(f"{name} must be nonnegative, got minimum {minimum!r}")


def _probability(value, name):
    minimum, maximum = value.min(), value.max()
    if minimum < 0 or maximum > 1:
        raise ValueError(
            f"{name} must be in [0, 1], got range [{minimum!r}, {maximum!r}]"
        )


def _times(value, *, integration=False):
    times = _array(value, "relative_times", (None,))
    _nonnegative(times, "relative_times")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("relative_times must be strictly increasing")
    if integration and (times.size < 2 or times[0] != 0):
        raise ValueError(
            "relative_times for integration must start at zero and have K >= 2"
        )
    return times


def _arrival_inputs(tau, ball, times, sigma):
    tau = _array(tau, "time_to_intercept", (None, None))
    ball = _array(ball, "ball_arrivals", (tau.shape[1],))
    _nonnegative(tau, "time_to_intercept")
    _nonnegative(ball, "ball_arrivals")
    return tau, ball, _times(times), _scalar(sigma, "arrival_time_sigma")


def _rates(value, n):
    rates = _array(value, "control_rates", (n,))
    _nonnegative(rates, "control_rates")
    return rates


def _cumulative(value, *, integration=False):
    H = _array(value, "cumulative_hazards", (None, None, None))
    _nonnegative(H, "cumulative_hazards")
    if np.any(H[:, :, 1:] < H[:, :, :-1]):
        raise ValueError("cumulative_hazards must be nondecreasing along time")
    if integration and (H.shape[-1] < 2 or np.any(H[:, :, 0] != 0)):
        raise ValueError(
            "cumulative_hazards for integration require K >= 2 and initial H = 0"
        )
    return H


def _survival(value, g, k):
    S = _array(value, "survival", (g, k))
    _probability(S, "survival")
    if np.any(S[:, 0] != 1) or np.any(S[:, 1:] > S[:, :-1]):
        raise ValueError(
            "survival for integration must start at one and be nonincreasing"
        )
    return S


def _finite_result(value, name):
    if not np.isfinite(value).all():
        raise FloatingPointError(
            f"{name} produced nonfinite values; intermediate arithmetic is unrepresentable"
        )
    return value


def _interval_count(extent, spacing, name):
    ratio = extent / spacing
    if (
        not math.isfinite(ratio)
        or ratio <= 0
        or ratio >= np.iinfo(np.intp).max // 8 - 1
    ):
        raise ValueError(
            f"{name} grid size is not representable; check extent/spacing and allocation size"
        )
    return math.ceil(ratio)


@dataclass(frozen=True)
class PitchControlModel:
    reaction_time: float = 0.7
    max_speed: float = 5
    arrival_time_sigma: float = 0.45
    ball_speed: float = 15
    attackers_control_rate: float = 4.3
    defenders_control_rate: float = 4.3
    integration_step: float = 0.05
    integration_horizon: float = 10
    gridpoint_spacing: float = 2.5

    def __post_init__(self):
        for field in fields(self):
            _scalar(
                getattr(self, field.name),
                field.name,
                allow_zero=field.name == "reaction_time",
            )


@dataclass(frozen=True)
class SpatialGrid:
    targets: NDArray
    x_centers: NDArray
    y_centers: NDArray
    x_edges: NDArray
    y_edges: NDArray
    shape: tuple[int, int]
    cell_area: float


@dataclass
class PitchControlResult:
    individual_control: NDArray
    residual: NDArray
    targets: NDArray

    cumulative_hazards: NDArray | None = None


def init_grid(length: float, width: float, spacing: float) -> SpatialGrid:
    length = _scalar(length, "length")
    width = _scalar(width, "width")
    spacing = _scalar(spacing, "spacing")
    n_x = _interval_count(length, spacing, "x")
    n_y = _interval_count(width, spacing, "y")
    if n_x * n_y > np.iinfo(np.intp).max // (2 * 8):
        raise ValueError("targets grid allocation size is not representable")

    half_l = length / 2.0
    half_w = width / 2.0

    # Cell boundaries spanning [-L/2, L/2] and [-W/2, W/2]
    x_edges = np.linspace(-half_l, half_l, n_x + 1)
    y_edges = np.linspace(-half_w, half_w, n_y + 1)

    # Midpoint of each cell
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    if (
        not np.isfinite(x_centers).all()
        or not np.isfinite(y_centers).all()
        or np.any(x_edges[1:] <= x_edges[:-1])
        or np.any(y_edges[1:] <= y_edges[:-1])
    ):
        raise FloatingPointError("spatial grid edges/centers are not representable")

    xx, yy = np.meshgrid(x_centers, y_centers)
    targets = np.column_stack([xx.ravel(), yy.ravel()])

    dx = length / n_x
    dy = width / n_y
    if not math.isfinite(dx * dy) or dx * dy <= 0:
        raise FloatingPointError("grid cell_area must be finite and positive")

    return SpatialGrid(
        targets=targets,
        x_centers=x_centers,
        y_centers=y_centers,
        x_edges=x_edges,
        y_edges=y_edges,
        shape=xx.shape,  # (n_y, n_x)
        cell_area=dx * dy,
    )


def init_time_grid(horizon: float, step: float):
    horizon = _scalar(horizon, "horizon")
    step = _scalar(step, "step")
    n_intervals = _interval_count(horizon, step, "time")
    result = np.linspace(0.0, horizon, n_intervals + 1)
    if (
        not np.isfinite(result).all()
        or result[0] != 0
        or result[-1] != horizon
        or np.any(result[1:] <= result[:-1])
    ):
        raise FloatingPointError(
            "time grid must have representable strictly increasing samples from 0 to horizon"
        )
    return result


def time_to_intercept(
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    targets: NDArray[np.float64],
    reaction_time: float,
    max_speed: float,
):
    positions = _array(positions, "positions", (None, 2))
    velocities = _array(velocities, "velocities", positions.shape)
    targets = _array(targets, "targets", (None, 2))
    reaction_time = _scalar(reaction_time, "reaction_time", allow_zero=True)
    max_speed = _scalar(max_speed, "max_speed")
    # calculate time to intercept
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        reaction_adj_pos = positions + reaction_time * velocities
        diff = targets[None, :, :] - reaction_adj_pos[:, None, :]
        result = reaction_time + np.linalg.norm(diff, axis=-1) / max_speed
    return _finite_result(result, "time_to_intercept")


def ball_arrival_times(
    ball_position: NDArray[np.float64], targets: NDArray[np.float64], ball_speed: float
):
    ball_position = _array(ball_position, "ball_position", (2,))
    targets = _array(targets, "targets", (None, 2))
    ball_speed = _scalar(ball_speed, "ball_speed")
    # calculate ball arribal time
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = np.linalg.norm(targets - ball_position, axis=1) / ball_speed
    return _finite_result(result, "ball_arrival_times")


def prob_arrival(
    time_to_intercept: NDArray[np.float64],
    ball_arrivals: NDArray[np.float64],
    relative_times: NDArray[np.float64],
    arrival_time_sigma: float,
) -> NDArray[np.float64]:
    """
    Calculate cumulative player arrival probabilities.

    Parameters
    ----------
    time_to_intercept : (N, G)
        Expected player interception times in seconds.
    ball_arrivals : (G,)
        Hypothetical ball arrival time at each target.
    relative_times : (K,)
        Evaluation times relative to ball arrival.
    arrival_time_sigma : float
        Standard deviation of arrival-time uncertainty.

    Returns
    -------
    arrival_probs : (N, G, K)
        Cumulative arrival probabilities.
    """
    time_to_intercept, ball_arrivals, relative_times, arrival_time_sigma = (
        _arrival_inputs(
            time_to_intercept, ball_arrivals, relative_times, arrival_time_sigma
        )
    )
    # calculate logistic arrival probability
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        alpha = np.pi / (np.sqrt(3) * arrival_time_sigma)
        time_differences = (
            ball_arrivals[None, :, None]
            + relative_times[None, None, :]
            - time_to_intercept[:, :, None]
        )
        result = expit(alpha * time_differences)
    return _finite_result(result, "prob_arrival")


def cause_specific_hazards(arrival_probabilities: NDArray, control_rates: NDArray):
    arrival_probabilities = _array(
        arrival_probabilities, "arrival_probabilities", (None, None, None)
    )
    _probability(arrival_probabilities, "arrival_probabilities")
    control_rates = _rates(control_rates, arrival_probabilities.shape[0])
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = arrival_probabilities * control_rates[:, None, None]
    return _finite_result(result, "cause_specific_hazards")


def cumulative_hazards(
    time_to_intercept: NDArray,
    ball_arrivals: NDArray,
    relative_times: NDArray,
    control_rates: NDArray,
    arrival_time_sigma: float,
):
    time_to_intercept, ball_arrivals, relative_times, arrival_time_sigma = (
        _arrival_inputs(
            time_to_intercept, ball_arrivals, relative_times, arrival_time_sigma
        )
    )
    control_rates = _rates(control_rates, time_to_intercept.shape[0])
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        alpha = np.pi / (np.sqrt(3) * arrival_time_sigma)
        b_jg = alpha * (ball_arrivals - time_to_intercept)
        z_jgk = b_jg[:, :, None] + (alpha * relative_times[None, None, :])
        q = np.logaddexp(0.0, z_jgk) - np.logaddexp(0.0, b_jg)[:, :, None]
        result = (control_rates[:, None, None] / alpha) * q
    _finite_result(result, "cumulative_hazards")
    _nonnegative(result, "computed cumulative_hazards")
    if relative_times[0] == 0 and np.any(result[:, :, 0] != 0):
        raise FloatingPointError("computed cumulative_hazards must start at zero")
    return result


def survival_function(cumulative_hazards: NDArray):
    cumulative_hazards = _cumulative(cumulative_hazards)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        agg = cumulative_hazards.sum(axis=(0))
        result = np.exp(-agg)
    return _finite_result(result, "survival_function")


def integrate_control_trapezoidal(
    hazards: NDArray,
    survival: NDArray,
    relative_times: NDArray,
):
    from scipy.integrate import trapezoid

    hazards = _array(hazards, "hazards", (None, None, None))
    _nonnegative(hazards, "hazards")
    relative_times = _times(relative_times, integration=True)
    if hazards.shape[-1] != relative_times.size:
        raise ValueError(
            f"hazards expected K={relative_times.size}, got shape {hazards.shape}"
        )
    survival = _survival(survival, hazards.shape[1], hazards.shape[2])
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        control_density = hazards * survival[None, :, :]
        result = trapezoid(
            control_density,
            x=relative_times,
            axis=-1,
        )
    return _finite_result(result, "integrate_control_trapezoidal")


def integrate_control(cumulative_hazards: NDArray, survival: NDArray):
    cumulative_hazards = _cumulative(cumulative_hazards, integration=True)
    survival = _survival(
        survival, cumulative_hazards.shape[1], cumulative_hazards.shape[2]
    )
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        expected_survival = np.exp(-cumulative_hazards.sum(axis=0))
        if not np.allclose(survival, expected_survival, atol=1e-12, rtol=1e-12):
            raise ValueError(
                "survival must agree with exp(-sum(cumulative_hazards)) (atol=rtol=1e-12)"
            )
        delta_H = np.diff(cumulative_hazards, axis=-1)
        incr = delta_H.sum(axis=0)
        interval_mass = survival[:, :-1] * -np.expm1(-incr)
        shares = np.divide(delta_H, incr, out=np.zeros_like(delta_H), where=incr > 0)
        result = (shares * interval_mass).sum(axis=-1)
    return _finite_result(result, "integrate_control")


def calculate_pitch_control(
    positions: NDArray,
    velocities: NDArray,
    ball_position: NDArray,
    targets: NDArray,
    control_rates: NDArray,
    model: PitchControlModel,
    store_cumulative_hazards: bool = False,
) -> PitchControlResult:
    if not isinstance(model, PitchControlModel):
        raise TypeError("model must be a PitchControlModel")
    if not isinstance(store_cumulative_hazards, (bool, np.bool_)):
        raise TypeError("store_cumulative_hazards must be Boolean")
    # Return the validated target array in exactly the same column order.
    targets = _array(targets, "targets", (None, 2))
    tti = time_to_intercept(
        positions,
        velocities,
        targets,
        model.reaction_time,
        model.max_speed,
    )

    arrivals = ball_arrival_times(
        ball_position,
        targets,
        model.ball_speed,
    )

    relative_times = init_time_grid(
        model.integration_horizon,
        model.integration_step,
    )

    cum_hazards = cumulative_hazards(
        tti,
        arrivals,
        relative_times,
        control_rates,
        model.arrival_time_sigma,
    )

    survival = survival_function(cum_hazards)

    control_probabilities = integrate_control(
        cum_hazards,
        survival,
    )

    residual = survival[:, -1].copy()

    return PitchControlResult(
        individual_control=control_probabilities,
        residual=residual,
        targets=targets,
        cumulative_hazards=(cum_hazards if store_cumulative_hazards else None),
    )


if __name__ == "__main__":
    from src.data.snapshots import load_snapshot

    frame = load_snapshot(match_id=1874553, period=2, frame=29152)
    model = PitchControlModel()
    grid = init_grid(frame.pitch_length, frame.pitch_width, model.gridpoint_spacing)
    control_rates = np.full((len(frame.positions),), model.attackers_control_rate)
    result = calculate_pitch_control(
        frame.positions,
        frame.velocities,
        frame.ball_position,
        grid.targets,
        control_rates,
        model,
        store_cumulative_hazards=True,
    )
    print(result.cumulative_hazards.shape)

    home_mask = frame.team_ids == frame.home_team_id
    away_mask = frame.team_ids == frame.away_team_id
    home_control = result.individual_control[home_mask].sum(axis=0)
    away_control = result.individual_control[away_mask].sum(axis=0)

    p = result.individual_control
    r = result.residual

    # Shape
    assert p.shape == (len(frame.positions), len(grid.targets))
    assert r.shape == (len(grid.targets),)

    # Finiteness
    assert np.isfinite(p).all()
    assert np.isfinite(r).all()

    # Probability bounds
    assert np.all(p >= -1e-12)
    assert np.all(p <= 1.0 + 1e-12)
    assert np.all(r >= 0.0)
    assert np.all(r <= 1.0)

    # Individual probability conservation
    assert np.allclose(
        p.sum(axis=0) + r,
        1.0,
        atol=1e-12,
        rtol=0.0,
    )

    # Team membership
    assert np.all(home_mask ^ away_mask)

    # Team probability conservation
    assert np.allclose(
        home_control + away_control + r,
        1.0,
        atol=1e-12,
        rtol=0.0,
    )

    print("All pitch control sanity checks passed.")

    from dataclasses import replace

    fine_model = replace(
        model,
        integration_step=0.025,
    )

    fine_result = calculate_pitch_control(
        frame.positions,
        frame.velocities,
        frame.ball_position,
        grid.targets,
        control_rates,
        fine_model,
    )

    error = np.abs(result.individual_control - fine_result.individual_control)

    print("Maximum difference:", error.max())
    print("Mean difference:", error.mean())
    print("95th percentile difference:", np.quantile(error, 0.95))

    from time import perf_counter

    runtimes = []

    for _ in range(10):
        start = perf_counter()

        result = calculate_pitch_control(
            frame.positions,
            frame.velocities,
            frame.ball_position,
            grid.targets,
            control_rates,
            model,
            store_cumulative_hazards=True,
        )

        runtimes.append(perf_counter() - start)

    print("Mean runtime:", np.mean(runtimes))
    print("Median runtime:", np.median(runtimes))
    print("Minimum runtime:", np.min(runtimes))

    from src.visualization.pitch import plot_pitch_control
    import matplotlib.pyplot as plt

    fig, ax = plot_pitch_control(frame, home_control, result.targets, show_labels=True)
    plt.show()
    # grid = init_grid(105, 68, 2.5)
    # frame = load_snapshot(match_id=1874553, period=2, frame=29152)
    # model = PitchControlModel()
    # grid = init_grid(frame.pitch_length, frame.pitch_width, model.gridpoint_spacing)
    # tti = time_to_intercept(
    #     frame.positions,
    #     frame.velocities,
    #     grid.targets,
    #     model.reaction_time,
    #     model.max_speed,
    # )
    # ball_arrivals = ball_arrival_times(
    #     frame.ball_position, grid.targets, model.ball_speed
    # )
    #
    # relative_times = init_time_grid(model.integration_horizon, model.integration_step)
    # probs = prob_arrival(tti, ball_arrivals, relative_times, model.arrival_time_sigma)
    #
    # control_rates = np.full((len(frame.positions),), model.attackers_control_rate)
    # hazards = cause_specific_hazards(probs, control_rates)
    # cum_hazards = cumulative_hazards(
    #     tti, ball_arrivals, relative_times, control_rates, model.arrival_time_sigma
    # )
    #
    # survival = survival_function(cum_hazards)
    # control_probabilities = integrate_control(cum_hazards, survival)
    #
    # residual = survival[:, -1]
    #
    # total_probability = control_probabilities.sum(axis=0) + residual
    #
    # conservation_error = np.abs(total_probability - 1.0)
    #
    # print("Max conservation error:", conservation_error.max())
    #
    # print("Mean conservation error:", conservation_error.mean())
