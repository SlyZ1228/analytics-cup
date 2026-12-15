r"""Plot three real-target survival curves without changing the numerical model.

Run from the repository root:
    .venv\Scripts\python.exe -B -m scripts.inspect_survival

Target selection uses snapshot positions, not reaction-projected positions.
All players, including goalkeepers and provider extrapolations, are included.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from src.data.snapshots import load_snapshot
from src.models.pitch_control import (
    PitchControlModel, ball_arrival_times, cumulative_hazards, init_grid,
    init_time_grid, survival_function, time_to_intercept,
)

ROOT = Path(__file__).resolve().parents[1]


def select_target_indices(positions, targets):
    """Choose crowded, near-one-isolated-player, and farthest grid cells.

    Crowded: most players within 10 m, then smallest third-nearest distance.
    Isolated: within 2.5 m of one player, maximizing second-nearest distance.
    Far: maximize nearest-player distance. Ties use original grid index.
    """
    if (positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 3
            or targets.ndim != 2 or targets.shape[1] != 2 or len(targets) < 3
            or not np.isfinite(positions).all() or not np.isfinite(targets).all()):
        raise ValueError("Selection needs finite (N,2)/(G,2) arrays with N,G >= 3")
    distances = np.linalg.norm(targets[:, None, :] - positions[None, :, :], axis=-1)
    ordered = np.sort(distances, axis=1)
    indices = np.arange(len(targets))
    crowded = int(np.lexsort((indices, ordered[:, 2], -(distances <= 10).sum(axis=1)))[0])
    near = indices[(ordered[:, 0] <= 2.5) & (indices != crowded)]
    if not len(near):
        raise ValueError("No separate candidate lies within 2.5 m of a player")
    isolated = int(near[np.lexsort((near, -ordered[near, 1]))[0]])
    remaining = indices[(indices != crowded) & (indices != isolated)]
    far = int(remaining[np.lexsort((remaining, -ordered[remaining, 0]))[0]])
    return [crowded, isolated, far]


def evaluate_diagnostic(snapshot, model):
    if model.attackers_control_rate != model.defenders_control_rate:
        raise ValueError("This diagnostic uses equal rates; unequal rates need an explicit attacking team")
    grid = init_grid(snapshot.pitch_length, snapshot.pitch_width, model.gridpoint_spacing)
    indices = select_target_indices(snapshot.positions, grid.targets)
    targets = grid.targets[indices]
    relative_times = init_time_grid(model.integration_horizon, model.integration_step)
    tau = time_to_intercept(snapshot.positions, snapshot.velocities, targets,
                            model.reaction_time, model.max_speed)
    ball_times = ball_arrival_times(snapshot.ball_position, targets, model.ball_speed)
    rates = np.full(len(snapshot.player_ids), model.attackers_control_rate)
    cumulative = cumulative_hazards(tau, ball_times, relative_times, rates, model.arrival_time_sigma)
    survival = survival_function(cumulative)
    if (survival.shape != (3, len(relative_times)) or not np.isfinite(survival).all()
            or not np.allclose(survival[:, 0], 1., atol=1e-12, rtol=0)
            or (survival < 0).any() or (survival > 1).any()
            or (np.diff(survival, axis=-1) > 1e-12).any()):
        raise ValueError("Survival shape, initial value, bounds or monotonicity check failed")
    selections = []
    for i, (kind, grid_index) in enumerate(zip(("Crowded", "Isolated", "Far"), indices)):
        distances = np.linalg.norm(snapshot.positions - targets[i], axis=1)
        order = np.argsort(distances, kind="stable")
        crossings = np.flatnonzero(survival[i] <= .5)
        nearest = int(order[0])
        selections.append(dict(
            kind=kind, grid_index=grid_index, target_xy_m=targets[i].tolist(),
            nearest_player_distance_m=float(distances[nearest]),
            second_nearest_distance_m=float(distances[order[1]]),
            players_within_10m=int((distances <= 10).sum()),
            nearest_player_id=int(snapshot.player_ids[nearest]),
            nearest_is_goalkeeper=bool(snapshot.goalkeeper_mask[nearest]),
            ball_arrival_s=float(ball_times[i]),
            first_sample_u_at_or_below_half=float(relative_times[crossings[0]]) if len(crossings) else None,
            survival_at_horizon=float(survival[i, -1]),
        ))
    report = dict(
        match_id=snapshot.match_id, period=snapshot.period, frame=snapshot.frame,
        timestamp=snapshot.timestamp, coordinates="native centered meters",
        interpretation="Probability the hypothetical ball remains uncontrolled u seconds after arriving at this target",
        parameters=asdict(model), actual_step_s=float(relative_times[1] - relative_times[0]),
        policy="All snapshot players; equal 4.3/s rates under defaults; no live-play inference",
        selection_rules=select_target_indices.__doc__, selections=selections,
        relative_times_s=relative_times.tolist(), survival=survival.tolist(),
    )
    return report, relative_times, survival


def plot_diagnostic(report, relative_times, survival):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    colors = ("#0072B2", "#D55E00", "#009E73")
    for i, (selection, color, style) in enumerate(zip(report["selections"], colors, ("-", "--", ":"))):
        label = selection["kind"]
        if label == "Isolated" and selection["nearest_is_goalkeeper"]:
            label += " (near goalkeeper)"
        ax.plot(relative_times, survival[i], label=label, color=color,
                linestyle=style, linewidth=2)
    ax.set(xlabel="Relative time u after hypothetical ball arrival (seconds)",
           ylabel="Survival S(u): probability ball remains uncontrolled",
           xlim=(0, relative_times[-1]), ylim=(-.02, 1.02))
    ax.grid(alpha=.25)
    ax.legend(title="Target location", loc="upper right")
    fig.suptitle("Uncontrolled-ball survival at three real target locations", fontsize=13)
    ax.set_title(f"Match {report['match_id']} · period {report['period']} · frame {report['frame']}"
                 f" · clock {report['timestamp']}", fontsize=10)
    details = []
    for selection in report["selections"]:
        x, y = selection["target_xy_m"]
        details.append(
            f"{selection['kind']:8s} xy=({x:6.2f}, {y:6.2f}) m; "
            f"nearest/2nd={selection['nearest_player_distance_m']:.2f}/{selection['second_nearest_distance_m']:.2f} m; "
            f"ball travel={selection['ball_arrival_s']:.2f} s"
        )
    fig.subplots_adjust(bottom=.29, top=.86)
    fig.text(.11, .15, "\n".join(details), family="monospace", fontsize=8.3, va="top")
    fig.text(.11, .035,
             "All 22 players included, including goalkeepers. Distances describe the snapshot; players move before ball arrival.",
             fontsize=8, color="0.3")
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", type=int, default=1874553)
    parser.add_argument("--period", type=int, default=2)
    parser.add_argument("--frame", type=int, default=29152)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/derived/survival_diagnostic")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snapshot = load_snapshot(args.match_id, args.period, args.frame)
    report, relative_times, survival = evaluate_diagnostic(snapshot, PitchControlModel())
    fig, _ = plot_diagnostic(report, relative_times, survival)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"survival_{args.match_id}_{args.period}_{args.frame}"
    image_path = args.output_dir / f"{stem}.png"
    fig.savefig(image_path, dpi=200)
    plt.close(fig)
    (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(image_path)
    for item in report["selections"]:
        print(f"{item['kind']}: {item['target_xy_m']}; within 10m={item['players_within_10m']}; "
              f"ball travel={item['ball_arrival_s']:.2f}s")


if __name__ == "__main__":
    main()
