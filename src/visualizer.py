"""
visualizer.py — All the figures of the project.

Figure 1 — Original image + gradient map
Figure 2 — Cost map with the optimal path overlaid
Figure 3 — Dijkstra vs naive path (Bresenham) comparison

Each function accepts an optional `save_path` argument to export the
figure at high resolution (300 dpi PNG by default).
"""

from __future__ import annotations

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable

from src.graph_builder import DIAGONAL_WEIGHT
from src.pathfinder import mean_pixel_cost, path_edge_cost

_TEXT_STROKE: list[patheffects.AbstractPathEffect] = [
    patheffects.withStroke(linewidth=2.5, foreground="black")
]


# ---------------------------------------------------------------------------
# Low-level utilities
# ---------------------------------------------------------------------------


def _path_to_arrays(
    path: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Splits a list of (row, col) into two numpy arrays."""
    rows = np.array([p[0] for p in path], dtype=float)
    cols = np.array([p[1] for p in path], dtype=float)
    return rows, cols


def _imshow_image(ax: Axes, image: np.ndarray) -> None:
    """Displays either a grayscale (H, W) or RGB (H, W, 3) [0, 1] image."""
    if image.ndim == 3:
        ax.imshow(np.clip(image, 0.0, 1.0))
    else:
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)


def _mark_point(ax: Axes, pixel: tuple[int, int], color: str, label: str) -> None:
    """Draws a high-contrast annotated marker using resolution-independent offset."""
    ax.plot(
        pixel[1],
        pixel[0],
        "o",
        color=color,
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=0.9,
        zorder=6,
    )
    ax.annotate(
        label,
        xy=(pixel[1], pixel[0]),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8.5,
        color=color,
        fontweight="bold",
        path_effects=_TEXT_STROKE,
        zorder=7,
    )


def _mark_endpoints_and_waypoints(
    ax: Axes,
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    waypoints: list[tuple[int, int]] | None = None,
) -> None:
    """Marks endpoints (merged as 'S/D' when closed) and optional waypoints."""
    if src_pixel == dst_pixel:
        _mark_point(ax, src_pixel, "#00FF88", "S/D")
    else:
        _mark_point(ax, src_pixel, "#00FF88", "S")
        _mark_point(ax, dst_pixel, "#FF7A00", "D")

    if waypoints:
        for i, wp in enumerate(waypoints):
            _mark_point(ax, wp, "#FFD700", f"W{i + 1}")


def _save(fig: Figure, save_path: str | None, dpi: int) -> None:
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  Figure saved -> {save_path}")


# ---------------------------------------------------------------------------
# Figure 1 — Original image + gradient map
# ---------------------------------------------------------------------------


def figure_image_and_gradient(
    image: np.ndarray,
    gradient: np.ndarray,
    save_path: str | None = None,
    dpi: int = 300,
) -> Figure:
    """
    Displays the input image (grayscale or RGB) and its gradient map side by side.
    """
    H, W = gradient.shape
    fig_h = float(np.clip(5.2 * (H / W) + 1.1, 4.2, 7.2))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, fig_h))
    fig.suptitle("Original image and gradient map", fontsize=14, fontweight="bold")

    _imshow_image(axes[0], image)
    axes[0].set_title("Input image" if image.ndim == 3 else "Grayscale image")
    axes[0].axis("off")

    im = axes[1].imshow(gradient, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Gradient map (Sobel)")
    axes[1].axis("off")

    divider = make_axes_locatable(axes[1])
    cax = divider.append_axes("right", size="4.5%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("|gradient I|  (normalized)", fontsize=9)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    _save(fig, save_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# Figure 2 — Cost map + optimal path
# ---------------------------------------------------------------------------


def figure_cost_and_path(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    waypoints: list[tuple[int, int]] | None = None,
    save_path: str | None = None,
    dpi: int = 300,
    *,
    diagonal_weight: float = DIAGONAL_WEIGHT,
    edge_cost: float | None = None,
) -> Figure:
    """
    Overlays the optimal path on the cost map.
    """
    H, W = cost_map.shape
    fig_w = 8.8
    fig_h = float(np.clip((fig_w - 1.2) * (H / W) + 1.2, 4.8, 8.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.suptitle("Cost map and optimal path (Dijkstra)", fontsize=13, fontweight="bold")

    im = ax.imshow(cost_map, cmap="viridis", vmin=0, vmax=1)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Pixel cost  c(p)", fontsize=9)

    rows, cols = _path_to_arrays(path)
    ax.plot(cols, rows, color="red", linewidth=1.8, label="Dijkstra path", zorder=4)

    _mark_endpoints_and_waypoints(ax, src_pixel, dst_pixel, waypoints=waypoints)

    total_cost = (
        edge_cost
        if edge_cost is not None
        else path_edge_cost(cost_map, path, diagonal_weight=diagonal_weight)
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(
        f"path cost: {total_cost:.2f}  |  mean cost/pixel: {mean_pixel_cost(cost_map, path):.3f}"
        f"  |  {len(path)} px",
        fontsize=10,
    )
    ax.axis("off")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    _save(fig, save_path, dpi)
    return fig


# ---------------------------------------------------------------------------
# Figure 3 — Dijkstra vs naive path comparison
# ---------------------------------------------------------------------------


def figure_comparison(
    image: np.ndarray,
    cost_map: np.ndarray,
    path_dijkstra: list[tuple[int, int]],
    path_naive: list[tuple[int, int]],
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    save_path: str | None = None,
    dpi: int = 300,
    *,
    waypoints: list[tuple[int, int]] | None = None,
    diagonal_weight: float = DIAGONAL_WEIGHT,
    edge_cost_dijkstra: float | None = None,
    edge_cost_naive: float | None = None,
) -> Figure:
    """
    Compares the Dijkstra path and the naive path (Bresenham straight line)
    overlaid on the original image.

    Both paths are scored on the exact objective Dijkstra minimizes (`path_edge_cost`)
    and on the length-independent `mean_pixel_cost`.
    """
    edge_dijkstra = (
        edge_cost_dijkstra
        if edge_cost_dijkstra is not None
        else path_edge_cost(cost_map, path_dijkstra, diagonal_weight=diagonal_weight)
    )
    edge_naive = (
        edge_cost_naive
        if edge_cost_naive is not None
        else path_edge_cost(cost_map, path_naive, diagonal_weight=diagonal_weight)
    )
    mean_dijkstra = mean_pixel_cost(cost_map, path_dijkstra)
    mean_naive = mean_pixel_cost(cost_map, path_naive)

    H, W = cost_map.shape
    fig_h = float(np.clip(6.2 * (H / W) + 1.5, 4.6, 8.2))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, fig_h), sharey=True)
    fig.suptitle(
        "Comparison: Dijkstra vs straight line (Bresenham)",
        fontsize=13,
        fontweight="bold",
    )

    panels = [
        (
            axes[0],
            path_dijkstra,
            "Dijkstra (optimal path)",
            "#FF4040",
            edge_dijkstra,
            mean_dijkstra,
        ),
        (
            axes[1],
            path_naive,
            "Straight line (naive)",
            "#4080FF",
            edge_naive,
            mean_naive,
        ),
    ]

    for ax, path, title, color, edge_cost, mean_cost in panels:
        _imshow_image(ax, image)

        rows, cols = _path_to_arrays(path)
        ax.plot(cols, rows, color=color, linewidth=2.0, label=title, zorder=4)

        _mark_endpoints_and_waypoints(ax, src_pixel, dst_pixel, waypoints=waypoints)

        ax.set_title(
            f"{title}\n"
            f"path cost: {edge_cost:.2f}  |  mean cost/pixel: {mean_cost:.3f}  "
            f"|  {len(path)} px",
            fontsize=9,
        )
        ax.axis("off")

    if edge_naive > 0:
        reduction = (edge_naive - edge_dijkstra) / edge_naive * 100.0
        caption = (
            f"Path cost reduction: {reduction:.1f}%"
            if reduction >= 0
            else f"Path cost difference: {-reduction:.1f}% higher than baseline"
        )
        fig.text(
            0.5,
            0.01,
            f"{caption}  (sum of edge weights — the quantity Dijkstra minimizes)",
            ha="center",
            fontsize=10,
            style="italic",
            color="#444444",
        )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
    _save(fig, save_path, dpi)
    return fig
