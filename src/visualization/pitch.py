from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.path import Path as MplPath
from mplsoccer import Pitch

from src.data.snapshots import MatchSnapshot, load_snapshot


def plot_snapshot(
    snapshot: MatchSnapshot,
    show_velocities: bool = True,
    show_labels: bool = False,
    reaction_time: float = 0.7,
    ax: Axes | None = None,
):
    points = np.vstack([snapshot.positions, snapshot.ball_position[None, :]])

    if show_velocities:
        points = np.vstack(
            [
                points,
                snapshot.positions + reaction_time * snapshot.velocities,
            ]
        )

    margin = 3.0  # meters beyond the outermost displayed object
    half_length = snapshot.pitch_length / 2
    half_width = snapshot.pitch_width / 2

    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=snapshot.pitch_length,
        pitch_width=snapshot.pitch_width,
        pad_left=max(4.0, -half_length - points[:, 0].min() + margin),
        pad_right=max(4.0, points[:, 0].max() - half_length + margin),
        pad_bottom=max(4.0, -half_width - points[:, 1].min() + margin),
        pad_top=max(4.0, points[:, 1].max() - half_width + margin),
    )

    # Allow using function with subplots outside of the funtions
    if ax == None:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    else:
        fig = ax.figure
    pitch.draw(ax=ax)

    player_s = 15
    pad_pt = 0

    cmap = {snapshot.home_team_id: "tab:blue", snapshot.away_team_id: "tab:red"}

    goalies_observed = snapshot.detected_mask & snapshot.goalkeeper_mask
    goalies_extrapolated = snapshot.extrapolated_mask & snapshot.goalkeeper_mask
    observed_players = pitch.scatter(
        x=snapshot.positions[snapshot.detected_mask & ~snapshot.goalkeeper_mask][:, 0],
        y=snapshot.positions[snapshot.detected_mask & ~snapshot.goalkeeper_mask][:, 1],
        s=player_s,
        c=[
            cmap[val]
            for val in snapshot.team_ids[
                snapshot.detected_mask & ~snapshot.goalkeeper_mask
            ]
        ],
        zorder=3,
        ax=ax,
    )
    extrapolated_players = pitch.scatter(
        x=snapshot.positions[snapshot.extrapolated_mask & ~snapshot.goalkeeper_mask][
            :, 0
        ],
        y=snapshot.positions[snapshot.extrapolated_mask & ~snapshot.goalkeeper_mask][
            :, 1
        ],
        s=player_s,
        facecolors="none",
        zorder=3,
        edgecolors=[
            cmap[val]
            for val in snapshot.team_ids[
                snapshot.extrapolated_mask & ~snapshot.goalkeeper_mask
            ]
        ],
        ax=ax,
    )
    observed_goalies = pitch.scatter(
        x=snapshot.positions[goalies_observed][:, 0],
        y=snapshot.positions[goalies_observed][:, 1],
        s=player_s,
        c=[cmap[val] for val in snapshot.team_ids[goalies_observed]],
        marker="s",
        zorder=4,
        ax=ax,
    )
    extrapolated_goalies = pitch.scatter(
        x=snapshot.positions[goalies_extrapolated][:, 0],
        y=snapshot.positions[goalies_extrapolated][:, 1],
        s=player_s,
        facecolors="none",
        edgecolors=[cmap[val] for val in snapshot.team_ids[goalies_extrapolated]],
        zorder=4,
        marker="s",
        ax=ax,
    )

    unknown_provenance = pitch.scatter(
        x=snapshot.positions[snapshot.unknown_detection_mask][:, 0],
        y=snapshot.positions[snapshot.unknown_detection_mask][:, 1],
        s=player_s,
        facecolors="black",
        marker="*",
        zorder=4,
        ax=ax,
    )

    ball = pitch.scatter(
        x=snapshot.ball_position[0],
        y=snapshot.ball_position[1],
        s=player_s * 1.25,
        marker="football",
        c="white",
        edgecolors="black",
        zorder=5,
        ax=ax,
    )

    if show_velocities:
        pos = snapshot.positions
        disp = snapshot.velocities * reaction_time  # shape (N, 2)

        # Skip stationary players and null/NaN velocities (e.g. first 5 frames of a half)
        valid = (
            np.isfinite(pos).all(axis=1)
            & np.isfinite(disp).all(axis=1)
            & (np.hypot(disp[:, 0], disp[:, 1]) > 1e-6)
        )

        arrows = None
        if valid.any():
            # Finalize layout so transData reflects the actual rendered axes size
            ax.figure.canvas.draw()
            r_px = (np.sqrt(player_s) / 2.0 + pad_pt) * (ax.figure.dpi / 72.0)

            # Offset by r_px along each arrow's exact visual direction in pixel space
            p0 = ax.transData.transform(pos[valid])
            p1 = ax.transData.transform(pos[valid] + disp[valid])
            d_px = p1 - p0
            d_norm = np.hypot(d_px[:, 0], d_px[:, 1])

            start_px = p0 + (d_px / d_norm[:, None]) * r_px
            start_xy = ax.transData.inverted().transform(start_px)

            arrows = ax.quiver(
                start_xy[:, 0],
                start_xy[:, 1],
                disp[valid, 0],
                disp[valid, 1],
                angles="xy",
                scale_units="xy",
                scale=1,  # change to 1 if want accurate reaction time distance coverage
                zorder=2,
                headaxislength=2,
                headlength=2,
                headwidth=2,
                width=0.0035,
            )

    if show_labels:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        player_px = ax.transData.transform(snapshot.positions)
        obstacles = ax.transData.transform(
            np.vstack([snapshot.positions, snapshot.ball_position[None, :]])
        )

        arrow_paths = []
        if show_velocities:
            tips_px = ax.transData.transform(
                snapshot.positions + reaction_time * snapshot.velocities
            )
            arrow_paths = [
                MplPath([start, end])
                for start, end in zip(player_px, tips_px)
                if np.linalg.norm(end - start) > 1e-6
            ]

        directions = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ]
        offsets = [
            (distance * dx, distance * dy)
            for distance in (10, 18, 26)
            for dx, dy in directions
        ]

        occupied = []

        for i, player_id in enumerate(snapshot.player_ids):
            label = ax.annotate(
                str(player_id),
                xy=snapshot.positions[i],
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=6,
                color=cmap[snapshot.team_ids[i]],
                zorder=6,
            )
            label.set_in_layout(False)

            best = None
            for offset in offsets:
                label.set_position(offset)
                box = label.get_window_extent(renderer).padded(3)

                outside = not (
                    ax.bbox.contains(box.x0, box.y0)
                    and ax.bbox.contains(box.x1, box.y1)
                )
                overlaps = sum(box.contains(*point) for point in obstacles) + sum(
                    box.overlaps(previous) for previous in occupied
                )
                arrow_hits = sum(
                    path.intersects_bbox(box, filled=False) for path in arrow_paths
                )
                score = (outside, overlaps, arrow_hits, np.hypot(*offset))

                if best is None or score < best[0]:
                    best = (score, offset, box)

            label.set_position(best[1])
            occupied.append(best[2])

    ax.set_title(
        f"Gameclock: {seconds_to_clock(snapshot.time_s)}\nPeriod {snapshot.period}, Frame {snapshot.frame}"
    )

    print(f"{snapshot.positions.shape}, {snapshot.extrapolated_mask.shape}")
    print(snapshot.extrapolated_mask)
    print(snapshot.positions[snapshot.extrapolated_mask])

    return fig, ax


def coord_norm(snapshot: MatchSnapshot):
    if snapshot.home_attacking_direction == 1:
        return snapshot
    elif snapshot.home_attacking_direction == -1:
        return replace(
            snapshot,
            positions=-snapshot.positions,
            velocities=-snapshot.velocities,
            ball_position=-snapshot.ball_position,
            home_attacking_direction=1,
        )
    else:
        raise ValueError()


def seconds_to_clock(seconds: float | None) -> str:
    if seconds == None:
        return "Unkown"
    total_cs = round(seconds * 100)
    sign = "-" if total_cs < 0 else ""
    total_s, cs = divmod(abs(total_cs), 100)
    mins, s = divmod(total_s, 60)
    hrs, mins = divmod(mins, 60)
    return f"{sign}{hrs:02d}:{mins:02d}:{s:02d}.{cs:02d}"


if __name__ == "__main__":
    second = load_snapshot(match_id=1874553, period=2, frame=29152)
    second_norm = coord_norm(second)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    _, first_half = plot_snapshot(second, ax=axs[0], show_labels=True)
    _, second_half = plot_snapshot(second_norm, ax=axs[1])
    plt.show()
