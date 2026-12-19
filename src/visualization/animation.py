import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

from matplotlib.animation import FuncAnimation
from mplsoccer import Pitch


def animate_spatial_surfaces(
    display_frames: dict,
    panels: list[dict],
    *,
    playback_speed: float = 1.0,
    show_velocities: bool = True,
    show_labels: bool = True,
    reaction_time: float = 0.7,
    trajectory: tuple | None = None,
    alpha: float = 0.65,
):
    """Animate matching tracking snapshots and spatial surfaces.

    Parameters
    ----------
    display_frames
        Mapping from relative time to dictionaries containing
        snapshot, targets, and arrays.

    panels
        List of surface specifications. Each specifies a field
        in arrays, title, colormap, and optional color scale.

    playback_speed
        Playback speed relative to real time.

    trajectory
        Optional tuple containing time values and a dictionary
        mapping metric labels to their corresponding values.

    Returns
    -------
    fig, animation
    """

    times = np.array(sorted(display_frames), dtype=float)

    if len(times) < 2:
        raise ValueError("At least two frames are required.")

    steps = np.diff(times)

    if not np.allclose(steps, steps[0]):
        raise ValueError("Animation frames must be equally spaced.")

    if playback_speed <= 0:
        raise ValueError("Playback speed must be positive.")

    interval = 1000 * steps[0] / playback_speed

    first = display_frames[times[0]]
    snapshot = first["snapshot"]

    n_panels = len(panels)

    if n_panels == 0:
        raise ValueError("At least one panel is required.")

    # Allocate a single figure and its axes once.
    if trajectory is None:
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(7.5 * n_panels, 5),
            layout="constrained",
        )

        pitch_axes = np.atleast_1d(axes)
        trajectory_ax = None

    else:
        fig = plt.figure(
            figsize=(7.5 * n_panels, 8),
            layout="constrained",
        )

        gs = fig.add_gridspec(
            2,
            n_panels,
            height_ratios=[3, 1],
        )

        pitch_axes = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]

        trajectory_ax = fig.add_subplot(gs[1, :])

    # Establish fixed pitch dimensions and target-grid ordering.
    coords = first["targets"]

    x_centers = np.unique(coords[:, 0])
    y_centers = np.unique(coords[:, 1])

    nx, ny = len(x_centers), len(y_centers)

    dx = x_centers[1] - x_centers[0]
    dy = y_centers[1] - y_centers[0]

    extent = (
        x_centers[0] - dx / 2,
        x_centers[-1] + dx / 2,
        y_centers[0] - dy / 2,
        y_centers[-1] + dy / 2,
    )

    # Precompute display-ordered surfaces, rather than sorting
    # target coordinates inside every animation update.
    prepared = []

    for t in times:
        data = display_frames[t]
        frame_coords = data["targets"]

        order = np.lexsort((frame_coords[:, 0], frame_coords[:, 1]))

        if not np.allclose(
            frame_coords[order],
            coords[np.lexsort((coords[:, 0], coords[:, 1]))],
        ):
            raise ValueError("Inconsistent target grid.")

        current = data["snapshot"]

        if (
            current.pitch_length != snapshot.pitch_length
            or current.pitch_width != snapshot.pitch_width
        ):
            raise ValueError("Pitch dimensions changed.")

        if len(current.player_ids) != len(snapshot.player_ids):
            raise ValueError("Player count changed.")

        surfaces = [
            np.ma.masked_invalid(data["arrays"][panel["field"]][order].reshape(ny, nx))
            for panel in panels
        ]

        prepared.append((current, surfaces))

    team_colors = {
        snapshot.home_team_id: "tab:blue",
        snapshot.away_team_id: "tab:red",
    }

    # Fix the display padding across the entire sequence.
    all_points = []

    for snap, _ in prepared:
        all_points.extend(
            [
                snap.positions,
                snap.ball_position[None, :],
            ]
        )

        if show_velocities:
            all_points.append(snap.positions + reaction_time * snap.velocities / 0.5)

    all_points = np.vstack(all_points)
    all_points = all_points[np.isfinite(all_points).all(axis=1)]

    half_length = snapshot.pitch_length / 2
    half_width = snapshot.pitch_width / 2

    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=snapshot.pitch_length,
        pitch_width=snapshot.pitch_width,
        pad_left=max(
            4.0,
            -half_length - all_points[:, 0].min() + 3,
        ),
        pad_right=max(
            4.0,
            all_points[:, 0].max() - half_length + 3,
        ),
        pad_bottom=max(
            4.0,
            -half_width - all_points[:, 1].min() + 3,
        ),
        pad_top=max(
            4.0,
            all_points[:, 1].max() - half_width + 3,
        ),
        line_zorder=2,
    )

    artist_groups = []

    # ----------------------------
    # Initialize persistent artists
    # ----------------------------

    for i, (ax, panel) in enumerate(zip(pitch_axes, panels)):
        pitch.draw(ax=ax)

        xlim, ylim = ax.get_xlim(), ax.get_ylim()

        im = ax.imshow(
            prepared[0][1][i],
            origin="lower",
            extent=extent,
            cmap=panel.get("cmap", "viridis"),
            vmin=panel.get("vmin", 0.0),
            vmax=panel.get("vmax", 1.0),
            interpolation=panel.get("interpolation", "bilinear"),
            alpha=alpha,
            zorder=1,
        )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(panel["title"])

        cbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.03,
            pad=0.02,
        )

        cbar.set_label(panel.get("colorbar_label", panel["title"]))

        # Persistent marker groups for each team,
        # detection status, and goalkeeper status.
        collections = []

        for team_id, color in team_colors.items():
            for detected in [True, False]:
                for keeper in [True, False]:
                    collection = ax.scatter(
                        [],
                        [],
                        s=38,
                        marker="s" if keeper else "o",
                        facecolors=color if detected else "none",
                        edgecolors="white" if detected else color,
                        linewidths=1.0,
                        zorder=4,
                    )

                    collections.append(
                        (
                            team_id,
                            detected,
                            keeper,
                            collection,
                        )
                    )

        unknown = ax.scatter(
            [],
            [],
            s=40,
            color="black",
            marker="*",
            zorder=4,
        )

        ball = ax.scatter(
            [],
            [],
            s=30,
            facecolors="white",
            edgecolors="black",
            zorder=5,
        )

        arrows = None

        if show_velocities:
            arrows = ax.quiver(
                snapshot.positions[:, 0],
                snapshot.positions[:, 1],
                snapshot.velocities[:, 0] * reaction_time,
                snapshot.velocities[:, 1] * reaction_time,
                angles="xy",
                scale_units="xy",
                scale=0.5,
                width=0.0035,
                headwidth=2.5,
                headaxislength=2,
                headlength=2.5,
                zorder=3,
            )

        labels = []

        if show_labels:
            for _ in snapshot.player_ids:
                label = ax.annotate(
                    "",
                    xy=(0, 0),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=7,
                    fontweight="bold",
                    zorder=6,
                    path_effects=[
                        pe.withStroke(
                            linewidth=1.5,
                            foreground="white",
                        )
                    ],
                )

                labels.append(label)

        artist_groups.append(
            {
                "image": im,
                "collections": collections,
                "unknown": unknown,
                "ball": ball,
                "arrows": arrows,
                "labels": labels,
            }
        )

    # Initialize the optional synchronized trajectory.
    cursor = None

    if trajectory_ax is not None:
        trajectory_times, series = trajectory

        for label, values in series.items():
            trajectory_ax.plot(
                trajectory_times,
                values,
                linewidth=2,
                label=label,
            )

        trajectory_ax.axvline(
            0,
            color="gray",
            linestyle="--",
            alpha=0.6,
        )

        cursor = trajectory_ax.axvline(
            times[0],
            color="black",
            linewidth=1.5,
        )

        trajectory_ax.set_xlabel("Time relative to logical pressing onset (s)")

        trajectory_ax.set_ylabel("Weighted probability (%)")
        trajectory_ax.grid(alpha=0.15)
        trajectory_ax.legend(ncol=2)

    timestamp = fig.suptitle("")

    # ----------------------------
    # Update existing artists only
    # ----------------------------

    def update(index):
        current, surfaces = prepared[index]

        for i, artists in enumerate(artist_groups):
            artists["image"].set_data(surfaces[i])

            # Player positions and tracking provenance.
            for (
                team_id,
                detected,
                keeper,
                collection,
            ) in artists["collections"]:
                provenance = (
                    current.detected_mask if detected else current.extrapolated_mask
                )

                mask = (
                    (current.team_ids == team_id)
                    & provenance
                    & (current.goalkeeper_mask == keeper)
                )

                collection.set_offsets(current.positions[mask])

            artists["unknown"].set_offsets(
                current.positions[current.unknown_detection_mask]
            )

            artists["ball"].set_offsets(current.ball_position[None, :])

            # Update quiver positions and vector components.
            if artists["arrows"] is not None:
                displacement = reaction_time * current.velocities

                invalid = ~np.isfinite(displacement).all(axis=1) | (
                    np.linalg.norm(displacement, axis=1) <= 1e-6
                )

                u = np.ma.array(
                    displacement[:, 0],
                    mask=invalid,
                )

                v = np.ma.array(
                    displacement[:, 1],
                    mask=invalid,
                )

                artists["arrows"].set_offsets(current.positions)

                artists["arrows"].set_UVC(u, v)

            # Consistent label positions relative to players.
            for j, label in enumerate(artists["labels"]):
                number = current.shirt_numbers[j]

                label.xy = tuple(current.positions[j])

                label.set_text(
                    str(number) if number is not None else str(current.player_ids[j])
                )

                label.set_color(team_colors[current.team_ids[j]])

        if cursor is not None:
            cursor.set_xdata([times[index], times[index]])

        timestamp.set_text(f"Time from logical onset: {times[index]:+.1f}s")

    update(0)

    animation = FuncAnimation(
        fig,
        update,
        frames=len(prepared),
        interval=interval,
        repeat=True,
        repeat_delay=1000,
        blit=False,
        cache_frame_data=False,
    )

    return fig, animation
