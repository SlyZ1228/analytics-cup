"""Snapshot and home-control display on centred metric pitches.

Use consistent player, velocity, ball and surface coordinates. Home/away colors
are independent of the model's attack/defense axis. Display arrows intentionally
scale relative velocity displacement; they are not calibrated interception paths.
"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox
from mplsoccer import Pitch
from numpy.typing import NDArray

from src.data.snapshots import MatchSnapshot, load_snapshot


def plot_snapshot(
    snapshot: MatchSnapshot,
    show_velocities: bool = True,
    show_labels: bool = False,
    reaction_time: float = 0.7,
    ax: Axes | None = None,
    *,
    anonymize: bool = True,
):
    """Plot a snapshot; compact labels use each player's roster shirt number.

    Set anonymize=False to display provider player IDs instead. Missing shirt
    numbers also fall back to player IDs. Neither choice changes the snapshot,
    its player order, or the plotted geometry.
    """
    points = np.vstack([snapshot.positions, snapshot.ball_position[None, :]])
    arrow_scale = 0.5

    if show_velocities:
        points = np.vstack(
            [
                points,
                snapshot.positions + reaction_time * snapshot.velocities / arrow_scale,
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

    ax.set_title(
        f"Gameclock: {seconds_to_clock(snapshot.time_s)}\nPeriod {snapshot.period}, Frame {snapshot.frame}"
    )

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
                scale=arrow_scale,  # change to 1 if want accurate reaction time distance coverage
                zorder=2,
                headaxislength=2,
                headlength=2,
                headwidth=2,
                width=0.0035,
            )

    if show_labels:
        _place_player_labels(
            ax,
            snapshot,
            cmap,
            player_s,
            arrows if show_velocities else None,
            anonymize=anonymize,
        )

    return fig, ax


def plot_pitch_control(
    snapshot: MatchSnapshot,
    home_pitch_control: NDArray,
    targets: NDArray,
    show_velocities: bool = True,
    show_labels: bool = False,
    reaction_time: float = 0.7,
    ax: Axes | None = None,
    *,
    anonymize: bool = True,
    alpha: float = 0.55,
    show_colorbar: bool = False,
) -> tuple[Figure, Axes]:
    """Overlay a home-team baseline control surface on the matching snapshot.

    Parameters
    ----------
    snapshot : MatchSnapshot
        Geometry already in the intended display frame; no implicit rotation here.
    home_pitch_control : ndarray, shape (G,)
        Home-team control, not automatically the chosen defending team's surface.
    targets : ndarray, shape (G,2)
        Matching metric target coordinates in the snapshot frame. Caller supplies
        a complete regular nondegenerate rectangular cell-centre grid.
    show_velocities, show_labels : bool
        Existing display options forwarded to plot_snapshot.
    reaction_time : float
        Seconds used for display displacement; quiver scale amplifies arrows.
    ax : matplotlib.axes.Axes or None
        Existing axes, or create the established snapshot figure.
    anonymize : bool
        Use shirt labels (provider ID fallback), rather than arbitrary row numbers.
    alpha : float
        Heatmap opacity.
    show_colorbar : bool
        Add the existing home-control colorbar.

    Returns
    -------
    tuple of matplotlib.figure.Figure, matplotlib.axes.Axes
        Existing visualization; target/value pairs are sorted jointly to y/x order.
        Blue represents home control, red away-side emphasis, not attack/defense roles.

    Notes
    -----
    Plot home control computed after normalization, or rotate geometry and target
    pairs consistently. A defensive surface for away cannot simply be passed as home
    control. Critical-defender outputs elsewhere are original player rows and must
    be mapped through snapshot.player_ids/shirt_numbers before labeling. This is a
    display check, not probability calibration. No fragility plotting API is implied.
    """
    return plot_spatial_surface(
        snapshot=snapshot,
        values=home_pitch_control,
        targets=targets,
        show_velocities=show_velocities,
        show_labels=show_labels,
        reaction_time=reaction_time,
        ax=ax,
        anonymize=anonymize,
        cmap="bwr_r",
        vmin=0.0,
        vmax=1.0,
        alpha=alpha,
        show_colorbar=show_colorbar,
        colorbar_label="Home Pitch Control",
        colorbar_ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )


def plot_spatial_surface(
    snapshot: MatchSnapshot,
    values: NDArray,
    targets: NDArray,
    show_velocities: bool = True,
    show_labels: bool = False,
    reaction_time: float = 0.7,
    ax: Axes | None = None,
    *,
    anonymize: bool = True,
    cmap="viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    norm=None,
    alpha: float = 0.65,
    interpolation: str = "bilinear",
    title: str | None = None,
    show_colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_ticks=None,
    colorbar_ticklabels=None,
) -> tuple[Figure, Axes]:
    """Plot a scalar spatial surface over a matching tracking snapshot.

    Values and targets must correspond in the same coordinate frame
    as the snapshot. Targets must form a complete, regular rectangular
    grid of cell centers.

    Continuous and categorical surfaces are supported through configurable
    colormaps, normalization, and interpolation. NaN values are masked.
    """

    values = np.ma.masked_invalid(np.ma.asarray(values, dtype=float))
    coords = np.asarray(targets, dtype=float)

    if values.ndim != 1 or coords.shape != (values.size, 2):
        raise ValueError("Expected values of shape (G,) and targets of shape (G, 2).")

    if not np.isfinite(coords).all():
        raise ValueError("Target coordinates must be finite.")

    x_centers = np.unique(coords[:, 0])
    y_centers = np.unique(coords[:, 1])

    n_x = len(x_centers)
    n_y = len(y_centers)

    if n_x < 2 or n_y < 2 or n_x * n_y != values.size:
        raise ValueError("Targets must form a complete rectangular grid.")

    if np.unique(coords, axis=0).shape[0] != values.size:
        raise ValueError("Duplicate target coordinates detected.")

    dx = np.diff(x_centers)
    dy = np.diff(y_centers)

    if not np.allclose(dx, dx[0]) or not np.allclose(dy, dy[0]):
        raise ValueError("Target spacing must be regular.")

    order = np.lexsort((coords[:, 0], coords[:, 1]))
    surface = values[order].reshape(n_y, n_x)

    extent = (
        x_centers[0] - dx[0] / 2,
        x_centers[-1] + dx[0] / 2,
        y_centers[0] - dy[0] / 2,
        y_centers[-1] + dy[0] / 2,
    )

    fig, ax = plot_snapshot(
        snapshot,
        show_velocities=show_velocities,
        show_labels=show_labels,
        reaction_time=reaction_time,
        ax=ax,
        anonymize=anonymize,
    )

    xlim, ylim = ax.get_xlim(), ax.get_ylim()

    normalization = {"norm": norm} if norm is not None else {"vmin": vmin, "vmax": vmax}

    im = ax.imshow(
        surface,
        origin="lower",
        extent=extent,
        cmap=cmap,
        interpolation=interpolation,
        alpha=alpha,
        zorder=1,
        **normalization,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if title is not None:
        ax.set_title(title)

    if show_colorbar:
        cbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.03,
            pad=0.02,
        )

        if colorbar_label is not None:
            cbar.set_label(colorbar_label)

        if colorbar_ticks is not None:
            cbar.set_ticks(colorbar_ticks)

        if colorbar_ticklabels is not None:
            cbar.set_ticklabels(colorbar_ticklabels)

    return fig, ax


def _place_player_labels(ax, snapshot, cmap, player_s, arrows=None, *, anonymize=True):
    """Balance label proximity with collisions inside a 14-point center tether.

    Crowded labels may overlap rather than move far from their own player. Marker
    extents and actual quiver polygons remain obstacles, but collision avoidance
    is a soft penalty rather than an absolute priority over association/proximity.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = fig.dpi / 72.0
    player_px = ax.transData.transform(snapshot.positions)
    n_players = len(snapshot.player_ids)
    if not n_players:
        return

    marker_centers = np.vstack(
        [player_px, ax.transData.transform(snapshot.ball_position[None, :])]
    )
    # Include marker radii/strokes, rather than testing only their center points.
    radii = (
        np.r_[np.full(n_players, np.sqrt(player_s) / 2), np.sqrt(player_s * 1.25) / 2]
        * pixels_per_point
        + 2.0
    )
    marker_boxes = np.column_stack(
        [marker_centers - radii[:, None], marker_centers + radii[:, None]]
    )
    arrow_paths = []
    if arrows is not None:
        offsets = arrows.get_offset_transform().transform(arrows.get_offsets())
        transform = arrows.get_transform()
        arrow_paths = [
            MplPath(transform.transform(path.vertices) + offset, path.codes)
            for path, offset in zip(arrows.get_paths(), offsets)
        ]

    def overlap_area(boxes, obstacles):
        size = np.maximum(
            0,
            np.minimum(boxes[:, None, 2:], obstacles[None, :, 2:])
            - np.maximum(boxes[:, None, :2], obstacles[None, :, :2]),
        )
        return size[..., 0] * size[..., 1]

    # Keep every label center close, including when full player IDs are requested.
    max_offset_points = 14.0
    angles = np.arange(16) * (2 * np.pi / 16)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    extra = np.array([0, 2, 4]) * pixels_per_point
    labels, base_centers, candidates, boxes, static_costs = [], [], [], [], []
    label_areas = []
    marker_areas = np.prod(marker_boxes[:, 2:] - marker_boxes[:, :2], axis=1)
    axes_box = np.array([[ax.bbox.x0, ax.bbox.y0, ax.bbox.x1, ax.bbox.y1]])
    for i, player_id in enumerate(snapshot.player_ids):
        shirt_number = snapshot.shirt_numbers[i]
        label = ax.annotate(
            str(shirt_number)
            if anonymize and shirt_number is not None
            else str(player_id),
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
        bounds = label.get_window_extent(renderer)
        half_size = np.array([bounds.width, bounds.height]) / 2 + 1.5
        base_centers.append(
            np.array([(bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2])
        )
        # Clear this label's own marker even for wide (six-digit) IDs.
        contact = np.abs(directions) @ half_size + radii[i] + 2.0
        offsets = (
            directions[None, :, :] * (contact[None, :] + extra[:, None])[:, :, None]
        ).reshape(-1, 2)
        offsets = offsets[
            np.linalg.norm(offsets, axis=1) <= max_offset_points * pixels_per_point
        ]
        # Vertical candidates fit ordinary IDs; retain a bounded fallback for
        # unusually large fonts/DPI instead of ever exceeding the tether.
        if not len(offsets):
            offsets = directions * (max_offset_points * pixels_per_point)
        centers = player_px[i] + offsets
        rects = np.column_stack([centers - half_size, centers + half_size])
        outside = np.maximum(
            0, np.prod(2 * half_size) - overlap_area(rects, axes_box)[:, 0]
        )
        outside[outside < 1e-6] = (
            0  # Ignore display-coordinate roundoff inside the axes.
        )
        marker_overlap = overlap_area(rects, marker_boxes)
        arrow_hits = np.array(
            [
                sum(
                    path.intersects_bbox(Bbox(rect.reshape(2, 2)), filled=True)
                    for path in arrow_paths
                )
                for rect in rects
            ]
        )
        labels.append(label)
        candidates.append(centers)
        boxes.append(rects)
        label_areas.append(float(np.prod(2 * half_size)))
        distance_points = (
            np.linalg.norm(centers - player_px[i], axis=1) / pixels_per_point
        )
        distances_to_players = np.linalg.norm(
            centers[:, None, :] - player_px[None, :, :], axis=-1
        )
        distances_to_players[:, i] = np.inf
        # Discourage a label looking more closely associated with another player.
        association_penalty = (
            np.maximum(
                0, distance_points - distances_to_players.min(axis=1) / pixels_per_point
            )
            ** 2
        )
        static_costs.append(
            (
                outside,
                distance_points**2
                + 2.0 * association_penalty
                + 150.0 * (marker_overlap / marker_areas[None, :]).sum(axis=1)
                + 20.0 * arrow_hits,
            )
        )

    chosen = np.full(n_players, -1, dtype=int)
    separation = np.linalg.norm(player_px[:, None, :] - player_px[None, :, :], axis=-1)
    crowding = (separation < 40 * pixels_per_point).sum(axis=1)
    order = np.lexsort((snapshot.player_ids, -crowding))

    def scores(i):
        other_indices = [j for j in range(n_players) if j != i and chosen[j] >= 0]
        others = [boxes[j][chosen[j]] for j in other_indices]
        overlaps = overlap_area(boxes[i], np.array(others).reshape(-1, 4))
        # Fractional overlap makes a slight touch cheaper than covering a label.
        # Normalize by the smaller box so one- and seven-digit labels are fair.
        denominator = np.minimum(label_areas[i], np.array(label_areas)[other_indices])
        label_penalty = 120.0 * (overlaps / denominator[None, :]).sum(axis=1)
        outside, cost = static_costs[i]
        return [
            (float(outside[k]), float(cost[k] + label_penalty[k]))
            for k in range(len(boxes[i]))
        ]

    # Place the hardest clusters first, then let earlier labels move too.
    for i in order:
        costs = scores(i)
        chosen[i] = min(range(len(costs)), key=costs.__getitem__)
    for sweep in range(6):
        changed = False
        for i in order if sweep % 2 == 0 else order[::-1]:
            costs = scores(i)
            best = min(range(len(costs)), key=costs.__getitem__)
            if costs[best] < costs[chosen[i]]:
                chosen[i] = best
                changed = True
        if not changed:
            break

    for i, label in enumerate(labels):
        offset = (candidates[i][chosen[i]] - base_centers[i]) / pixels_per_point
        label.set_position(tuple(offset))


def coord_norm(snapshot: MatchSnapshot):
    """Rotate native geometry so the home team attacks towards positive x.

    Parameters
    ----------
    snapshot : MatchSnapshot
        Home attacking direction +1 or -1; unknown/other direction raises ValueError.

    Returns
    -------
    MatchSnapshot
        Same object when direction is +1; otherwise a dataclass replacement with
        negated positions/velocities/ball and direction +1. Other arrays retain identity.

    Notes
    -----
    Idempotent: the normalized direction flag prevents reversing twice. Home
    is not necessarily attacking/defending in the analysis. No target surface is
    accepted here: generate/evaluate targets afterward or transform existing target
    pairs too. Gaussian spatial weights must use the same coordinate frame.
    """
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
        raise ValueError("Attacking direction value is invalid, not 1 or -1")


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
    _, first_half = plot_snapshot(second, ax=axs[0], show_labels=True, anonymize=True)
    _, second_half = plot_snapshot(
        second_norm, ax=axs[1], show_labels=True, anonymize=True
    )
    plt.show()
