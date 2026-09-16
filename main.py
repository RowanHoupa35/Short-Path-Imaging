"""
main.py — Entry point of the project.

Two modes
---------
Interactive (default): the image opens in a window and the contour snaps to
edges under the cursor in real time (live-wire). Left click pins an anchor,
`c` closes the contour, `enter` finishes.

    python main.py --image data/mri/brain_axial_05.png

Non-interactive: pass the endpoints and nothing opens a window. Useful for
scripting, regression tests and regenerating the README figures.

    python main.py --image data/mri/brain_axial_05.png \
        --src 60,60 --dst 200,190 --save-figures results/ --no-show

Coordinates are given as ROW,COL in the *original* image, and are remapped
automatically when `--max-size` downscales the image.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.cost_map import (
    compute_cost_map,
    compute_gradient_map,
    downscale_to_max_size,
    load_image,
)
from src.graph_builder import build_graph
from src.interactive import LiveWireSelector
from src.pathfinder import (
    check_pixel,
    find_path_multipoint,
    mean_pixel_cost,
    path_edge_cost,
    straight_line_multipoint,
)
from src.visualizer import (
    figure_comparison,
    figure_cost_and_path,
    figure_image_and_gradient,
)

DEFAULT_MAX_SIZE = 1536


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------


def parse_pixel(text: str) -> tuple[int, int]:
    """Parses a "ROW,COL" CLI argument into a pixel tuple."""
    parts = text.replace(" ", "").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Expected ROW,COL (two integers separated by a comma), got {text!r}."
        )
    try:
        row, col = (int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Expected ROW,COL with integer values, got {text!r}."
        ) from None
    if row < 0 or col < 0:
        raise argparse.ArgumentTypeError(f"Pixel coordinates must be >= 0, got {text!r}.")
    return row, col


def rescale_pixel(
    pixel: tuple[int, int],
    scale: float,
    image_shape: tuple[int, int],
) -> tuple[int, int]:
    """
    Maps a pixel of the original image onto the (possibly downscaled) one.

    Clipped to stay in bounds, so a coordinate sitting exactly on the border
    cannot wrap onto the next row.
    """
    H, W = image_shape
    row = int(np.clip(round(pixel[0] * scale), 0, H - 1))
    col = int(np.clip(round(pixel[1] * scale), 0, W - 1))
    return row, col


# ---------------------------------------------------------------------------
# Interactive selection
# ---------------------------------------------------------------------------


def select_waypoints_interactively(
    gray: np.ndarray, graph, image_shape: tuple[int, int]
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Opens the live-wire window and returns (anchors, contour).

    Returns two empty lists if the user picked fewer than two anchors.
    """
    print("\n=== Interactive live-wire selection ===")
    print("  left click: place an anchor        mouse move: live preview")
    print("  u / backspace: undo                c: close the contour")
    print("  enter or right click: finish       escape: clear")

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")

    selector = LiveWireSelector(ax, graph, image_shape)
    plt.show(block=True)
    selector.disconnect()

    if len(selector.anchors) < 2:
        return [], []
    return selector.anchors, selector.path


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------


def run(
    image_path: str,
    sigma: float = 1.5,
    alpha: float = 8.0,
    grad_threshold: float = 0.0,
    connectivity: int = 8,
    max_size: int = DEFAULT_MAX_SIZE,
    src: tuple[int, int] | None = None,
    dst: tuple[int, int] | None = None,
    via: list[tuple[int, int]] | None = None,
    save_dir: str | None = None,
    compare: bool = True,
    show: bool = True,
    dpi: int = 300,
) -> list[tuple[int, int]]:
    """
    Runs the full pipeline and returns the computed contour.

    Returns an empty list if the interactive selection was cancelled.
    """
    print("\n=== Loading and preparing the image ===")
    gray = load_image(image_path)
    original_shape = gray.shape
    gray, scale = downscale_to_max_size(gray, max_size)
    H, W = gray.shape

    if scale != 1.0:
        print(
            f"  Image loaded: {original_shape[1]}x{original_shape[0]} px, "
            f"downscaled to {W}x{H} (--max-size {max_size}, use 0 to disable)"
        )
    else:
        print(f"  Image loaded: {W}x{H} pixels")

    gradient = compute_gradient_map(gray, sigma=sigma)
    cost_map = compute_cost_map(
        gray, sigma=sigma, alpha=alpha, grad_threshold=grad_threshold
    )
    print(f"  Cost map computed (sigma={sigma}, alpha={alpha}, threshold={grad_threshold})")

    # --- Figure 1 ---
    save1 = os.path.join(save_dir, "fig1_gradient.png") if save_dir else None
    figure_image_and_gradient(gray, gradient, save_path=save1, dpi=dpi)

    print("\n=== Building the graph ===")
    graph = build_graph(cost_map, connectivity=connectivity)
    print(f"  Graph built: {graph.shape[0]} nodes, {graph.nnz} edges, "
          f"{connectivity}-connectivity")

    # --- Waypoints: CLI or interactive ---
    if src is not None and dst is not None:
        requested = [src, *(via or []), dst]
        # Validate against the *original* image: rescale_pixel clips, which
        # absorbs border rounding but would otherwise silently accept a
        # grossly out-of-range coordinate.
        for pixel in requested:
            check_pixel(pixel, original_shape)
        waypoints = [rescale_pixel(p, scale, (H, W)) for p in requested]
        print(f"\n=== Waypoints from the command line: {waypoints} ===")
        print("\n=== Computing the shortest path ===")
        path_opt = find_path_multipoint(graph, waypoints, (H, W))
    else:
        waypoints, path_opt = select_waypoints_interactively(gray, graph, (H, W))
        if not waypoints:
            print("  Cancelled: at least 2 anchors are required.")
            return []

    anchor_src, anchor_dst = waypoints[0], waypoints[-1]
    intermediate = waypoints[1:-1]
    # Same waypoints for both paths, otherwise the comparison is rigged.
    path_straight = straight_line_multipoint(waypoints)

    # `path_edge_cost` is the objective Dijkstra minimizes; the mean cost per
    # pixel is length-independent, so it compares paths of different lengths
    # fairly.
    print(
        f"  Dijkstra path : {len(path_opt):5d} px | "
        f"path cost = {path_edge_cost(cost_map, path_opt):8.3f} | "
        f"mean cost/px = {mean_pixel_cost(cost_map, path_opt):.3f}"
    )
    print(
        f"  Naive path    : {len(path_straight):5d} px | "
        f"path cost = {path_edge_cost(cost_map, path_straight):8.3f} | "
        f"mean cost/px = {mean_pixel_cost(cost_map, path_straight):.3f}"
    )

    # --- Figure 2 ---
    save2 = os.path.join(save_dir, "fig2_path.png") if save_dir else None
    figure_cost_and_path(
        cost_map,
        path_opt,
        anchor_src,
        anchor_dst,
        waypoints=intermediate or None,
        save_path=save2,
        dpi=dpi,
    )

    # --- Figure 3 ---
    if compare:
        save3 = os.path.join(save_dir, "fig3_comparison.png") if save_dir else None
        figure_comparison(
            gray,
            cost_map,
            path_opt,
            path_straight,
            anchor_src,
            anchor_dst,
            save_path=save3,
            dpi=dpi,
        )

    if show:
        plt.show(block=True)
    else:
        plt.close("all")

    print("\nDone.")
    return path_opt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shortest-path contour segmentation in an image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to the input image (required)."
    )
    parser.add_argument(
        "--sigma", type=float, default=1.5,
        help="Gaussian smoothing parameter (default: 1.5)."
    )
    parser.add_argument(
        "--alpha", type=float, default=8.0,
        help="Edge sensitivity: cost = exp(-alpha * grad) (default: 8)."
    )
    parser.add_argument(
        "--grad-threshold", type=float, default=0.0, dest="grad_threshold",
        help="Gradient threshold [0,1]: ignores weak edges such as shadows (default: 0.0)."
    )
    parser.add_argument(
        "--connectivity", type=int, choices=[4, 8], default=8,
        help="Graph connectivity: 4 or 8 (default: 8)."
    )
    parser.add_argument(
        "--max-size", type=int, default=DEFAULT_MAX_SIZE, dest="max_size",
        help=(
            "Downscale the image so its largest side is at most this many pixels "
            f"(default: {DEFAULT_MAX_SIZE}, 0 disables it). The graph holds one node "
            "per pixel, so a full-resolution photo can cost several GB of RAM."
        ),
    )
    parser.add_argument(
        "--src", type=parse_pixel, default=None, metavar="ROW,COL",
        help="Start pixel; skips the interactive window (requires --dst)."
    )
    parser.add_argument(
        "--dst", type=parse_pixel, default=None, metavar="ROW,COL",
        help="End pixel; skips the interactive window (requires --src)."
    )
    parser.add_argument(
        "--via", type=parse_pixel, action="append", default=None, metavar="ROW,COL",
        help="Intermediate waypoint, repeatable. Requires --src and --dst."
    )
    parser.add_argument(
        "--save-figures", metavar="DIR", default=None, dest="save_figures",
        help="Directory where figures are saved."
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="Resolution of the saved figures (default: 300)."
    )
    parser.add_argument(
        "--no-compare", action="store_true",
        help="Disables the Dijkstra vs naive comparison figure."
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Never open a window (headless: use with --src/--dst and --save-figures)."
    )

    args = parser.parse_args(argv)

    if (args.src is None) != (args.dst is None):
        parser.error("--src and --dst must be given together.")
    if args.via and args.src is None:
        parser.error("--via requires --src and --dst.")
    if args.no_show and args.src is None:
        parser.error("--no-show requires --src and --dst (there is nothing to click).")

    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.no_show:
        matplotlib.use("Agg", force=True)

    if args.save_figures:
        os.makedirs(args.save_figures, exist_ok=True)

    path = run(
        image_path=args.image,
        sigma=args.sigma,
        alpha=args.alpha,
        grad_threshold=args.grad_threshold,
        connectivity=args.connectivity,
        max_size=args.max_size,
        src=args.src,
        dst=args.dst,
        via=args.via,
        save_dir=args.save_figures,
        compare=not args.no_compare,
        show=not args.no_show,
        dpi=args.dpi,
    )
    return 0 if path else 1


if __name__ == "__main__":
    sys.exit(main())
