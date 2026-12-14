from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit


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


def init_grid(length: float, width: float, spacing: float):
    half_l = length / 2.0
    half_w = width / 2.0

    # Add a tiny epsilon (k * 1e-9) so the upper endpoint is included cleanly
    x = np.arange(-half_l, half_l + spacing * 1e-9, spacing)
    y = np.arange(-half_w, half_w + spacing * 1e-9, spacing)

    xx, yy = np.meshgrid(x, y)

    # Returns an (N, 2) array of [x, y] coordinate pairs
    return np.column_stack([xx.ravel(), yy.ravel()])


def time_to_intercept(
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
    targets: NDArray[np.float64],
    reaction_time: float,
    max_speed: float,
):
    # calculate time to intercept
    reaction_adj_pos = positions + reaction_time * velocities
    diff = targets[None, :, :] - reaction_adj_pos[:, None, :]
    return reaction_time + np.linalg.norm(diff, axis=-1) / max_speed


def ball_arrival_times(
    ball_position: NDArray[np.float64], targets: NDArray[np.float64], ball_speed: float
):
    # calculate ball arribal time
    return np.linalg.norm(targets - ball_position, axis=1) / ball_speed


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
    # calculate logistic arrival probability
    alpha = np.pi / (np.sqrt(3) * arrival_time_sigma)

    time_differences = (
        ball_arrivals[None, :, None]
        + relative_times[None, None, :]
        - time_to_intercept[:, :, None]
    )
    return expit(alpha * time_differences)


if __name__ == "__main__":
    from src.data.snapshots import load_snapshot

    frame = load_snapshot(match_id=1874553, period=2, frame=29152)
    model = PitchControlModel()
    grid = init_grid(frame.pitch_length, frame.pitch_width, model.gridpoint_spacing)
    tti = time_to_intercept(
        frame.positions,
        frame.velocities,
        grid,
        model.reaction_time,
        model.max_speed,
    )
    ball_arrivals = ball_arrival_times(frame.ball_position, grid, model.ball_speed)

    u = np.arange(0, model.integration_horizon, model.integration_step)
    probs = prob_arrival(tti, ball_arrivals, u, model.arrival_time_sigma)

    print(grid.shape)
    print(probs.shape)
