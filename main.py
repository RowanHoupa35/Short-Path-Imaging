r"""
main.py — Entry point of the project.

Two modes
---------
Interactive (default): the image opens in a window and the contour snaps to
edges under the cursor in real time (live-wire). Left click pins an anchor,
`c` closes the contour, `enter` finishes.

    python main.py --image data/ct/brain_axial_05.png

Non-interactive: pass the endpoints and nothing opens a window. Useful for
scripting, regression tests and regenerating the README figures.

    python main.py --image data/ct/brain_axial_05.png \
        --src 60,60 --dst 200,190 --save-figures results/ --no-show

Coordinates are given as ROW,COL in the *original* image, and are remapped
automatically when `--max-size` downscales the image.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix

from src.cost_map import (
    EdgeMode,
    compute_edge_cost_feature,
    compute_gradient_components,
    cost_map_from_gradient,
    downscale_to_max_size,
    load_image,
)
from src.exporter import export_contour, export_mask_png
from src.graph_builder import build_graph
from src.pathfinder import (
    check_pixel,
    find_path_multipoint,
    mean_pixel_cost,
    path_edge_cost,
    straight_line_multipoint,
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
    image: np.ndarray, graph: csr_matrix, image_shape: tuple[int, int]
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Opens the live-wire window and returns ``(waypoints, contour)``.

    For contours closed with ``c``, ``waypoints`` ends with ``anchors[0]`` so
    downstream comparison evaluates a closed naive baseline. Returns two empty
    lists if the user picked fewer than two anchors.
    """
    import matplotlib.pyplot as plt

    from src.interactive import LiveWireSelector

    print("\n=== Interactive live-wire selection ===")
    print("  left click: place an anchor        mouse move: live preview")
    print("  u / backspace: undo                c: close the contour")
    print("  enter or right click: finish       escape: clear")

    _, ax = plt.subplots(figsize=(9, 9))
    if image.ndim == 3:
        ax.imshow(np.clip(image, 0.0, 1.0))
    else:
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")

    selector = LiveWireSelector(ax, graph, image_shape)
    plt.show(block=True)
    selector.disconnect()

    if len(selector.anchors) < 2:
        return [], []
    return selector.waypoints, selector.path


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
    *,
    use_color: bool = False,
    edge_mode: EdgeMode = "none",
    edge_weight: float = 0.0,
    direction_weight: float = 0.0,
    export_contour_paths: list[str] | None = None,
    export_mask_path: str | None = None,
) -> list[tuple[int, int]]:
    """
    Runs the full pipeline and returns the computed contour.

    Returns an empty list if the interactive selection was cancelled.
    """
    if (src is None) != (dst is None):
        raise ValueError("src and dst must be provided together.")
    if via and src is None:
        raise ValueError("via requires both src and dst.")
    if dpi <= 0:
        raise ValueError(f"dpi must be > 0, got {dpi}.")
    if max_size < 0:
        raise ValueError(f"max_size must be >= 0, got {max_size}.")

    print("\n=== Loading and preparing the image ===")
    image = load_image(image_path, as_gray=not use_color)
    original_shape = (image.shape[0], image.shape[1])

    # Validate CLI coordinates against the *original* image BEFORE building the
    # graph or rendering/saving any figures.
    requested: list[tuple[int, int]] | None = None
    if src is not None and dst is not None:
        requested = [src, *(via or []), dst]
        for pixel in requested:
            check_pixel(pixel, original_shape)

    image, scale = downscale_to_max_size(image, max_size)
    H, W = image.shape[0], image.shape[1]

    if scale != 1.0:
        print(
            f"  Image loaded: {original_shape[1]}x{original_shape[0]} px, "
            f"downscaled to {W}x{H} (--max-size {max_size}, use 0 to disable)"
        )
    else:
        print(f"  Image loaded: {W}x{H} pixels")

    # Compute the gradient once and reuse it for both Figure 1 and cost_map.
    color_active = use_color and image.ndim == 3
    gradient, unit_gr, unit_gc = compute_gradient_components(
        image, sigma=sigma, use_color=color_active
    )
    edge_feature = (
        compute_edge_cost_feature(image, mode=edge_mode, sigma=sigma)
        if edge_mode != "none" and edge_weight > 0.0
        else None
    )
    cost_map = cost_map_from_gradient(
        gradient,
        alpha=alpha,
        grad_threshold=grad_threshold,
        edge_feature=edge_feature,
        edge_weight=edge_weight,
    )
    color_label = "CIELAB" if color_active else "grayscale"
    print(
        f"  Cost map computed ({color_label}, sigma={sigma}, alpha={alpha}, "
        f"threshold={grad_threshold}, edge={edge_mode}:{edge_weight}, "
        f"dir_weight={direction_weight})"
    )

    grad_unit = (unit_gr, unit_gc) if direction_weight > 0.0 else None
    grad_mag = gradient if direction_weight > 0.0 else None

    print("\n=== Building the graph ===")
    graph = build_graph(
        cost_map,
        connectivity=connectivity,
        grad_unit=grad_unit,
        grad_magnitude=grad_mag,
        direction_weight=direction_weight,
    )
    print(f"  Graph built: {graph.shape[0]} nodes, {graph.nnz} edges, {connectivity}-connectivity")

    # --- Waypoints: CLI or interactive ---
    if requested is not None:
        waypoints = [rescale_pixel(p, scale, (H, W)) for p in requested]
        print(f"\n=== Waypoints from the command line: {waypoints} ===")
        print("\n=== Computing the shortest path ===")
        path_opt = find_path_multipoint(graph, waypoints, (H, W))
    else:
        waypoints, path_opt = select_waypoints_interactively(image, graph, (H, W))
        if not waypoints:
            print("  Cancelled: at least 2 anchors are required.")
            return []

    anchor_src, anchor_dst = waypoints[0], waypoints[-1]
    intermediate = waypoints[1:-1]
    # Same waypoints AND same connectivity for both paths, so comparison is fair.
    path_straight = straight_line_multipoint(waypoints, connectivity=connectivity)

    cost_opt = path_edge_cost(
        cost_map,
        path_opt,
        grad_unit=grad_unit,
        grad_magnitude=grad_mag,
        direction_weight=direction_weight,
    )
    cost_straight = path_edge_cost(
        cost_map,
        path_straight,
        grad_unit=grad_unit,
        grad_magnitude=grad_mag,
        direction_weight=direction_weight,
    )

    print(
        f"  Dijkstra path : {len(path_opt):5d} px | "
        f"path cost = {cost_opt:8.3f} | "
        f"mean cost/px = {mean_pixel_cost(cost_map, path_opt):.3f}"
    )
    print(
        f"  Naive path    : {len(path_straight):5d} px | "
        f"path cost = {cost_straight:8.3f} | "
        f"mean cost/px = {mean_pixel_cost(cost_map, path_straight):.3f}"
    )

    # --- Exports (JSON / CSV / NPY / binary mask PNG) ---
    if export_contour_paths:
        meta = {
            "image": image_path,
            "original_shape": [original_shape[0], original_shape[1]],
            "scale": scale,
            "sigma": sigma,
            "alpha": alpha,
            "grad_threshold": grad_threshold,
            "connectivity": connectivity,
            "color": color_active,
            "edge_mode": edge_mode,
            "edge_weight": edge_weight,
            "direction_weight": direction_weight,
            "path_cost": cost_opt,
            "mean_pixel_cost": mean_pixel_cost(cost_map, path_opt),
        }
        for out_path in export_contour_paths:
            saved = export_contour(
                path_opt,
                out_path,
                waypoints=waypoints,
                image_shape=(H, W),
                metadata=meta,
            )
            print(f"  Contour exported -> {saved}")

    if export_mask_path:
        saved_mask = export_mask_png(path_opt, (H, W), export_mask_path)
        print(f"  Mask exported -> {saved_mask}")

    # --- Figures (only rendered when displayed or saved) ---
    if show or save_dir:
        import matplotlib.pyplot as plt

        from src.visualizer import (
            figure_comparison,
            figure_cost_and_path,
            figure_image_and_gradient,
        )

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        save1 = os.path.join(save_dir, "fig1_gradient.png") if save_dir else None
        figure_image_and_gradient(image, gradient, save_path=save1, dpi=dpi)

        save2 = os.path.join(save_dir, "fig2_path.png") if save_dir else None
        figure_cost_and_path(
            cost_map,
            path_opt,
            anchor_src,
            anchor_dst,
            waypoints=intermediate or None,
            save_path=save2,
            dpi=dpi,
            edge_cost=cost_opt,
        )

        if compare:
            save3 = os.path.join(save_dir, "fig3_comparison.png") if save_dir else None
            figure_comparison(
                image,
                cost_map,
                path_opt,
                path_straight,
                anchor_src,
                anchor_dst,
                waypoints=intermediate or None,
                save_path=save3,
                dpi=dpi,
                edge_cost_dijkstra=cost_opt,
                edge_cost_naive=cost_straight,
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
        "--image",
        required=True,
        help="Path to the input image (required).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=1.5,
        help="Gaussian smoothing parameter >= 0 (default: 1.5).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=8.0,
        help="Edge sensitivity > 0: cost = exp(-alpha * grad) (default: 8.0).",
    )
    parser.add_argument(
        "--grad-threshold",
        type=float,
        default=0.0,
        dest="grad_threshold",
        help="Gradient threshold in [0, 1]: ignores weak edges (default: 0.0).",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Use perceptual CIELAB color gradient (Di Zenzo) on RGB images.",
    )
    parser.add_argument(
        "--edge-mode",
        choices=["none", "laplacian", "canny"],
        default="none",
        dest="edge_mode",
        help="Optional Intelligent Scissors edge localization term (default: none).",
    )
    parser.add_argument(
        "--edge-weight",
        type=float,
        default=0.0,
        dest="edge_weight",
        help="Blending weight in [0, 1] for --edge-mode (default: 0.0).",
    )
    parser.add_argument(
        "--direction-weight",
        type=float,
        default=0.0,
        dest="direction_weight",
        help="Penalty >= 0 for transitions crossing the local gradient direction (default: 0.0).",
    )
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[4, 8],
        default=8,
        help="Graph connectivity: 4 or 8 (default: 8).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=DEFAULT_MAX_SIZE,
        dest="max_size",
        help=(
            "Downscale the image so its largest side is at most this many pixels "
            f"(default: {DEFAULT_MAX_SIZE}, 0 disables it). The graph holds one node "
            "per pixel, so a full-resolution photo can cost >1.5 GB of RAM."
        ),
    )
    parser.add_argument(
        "--src",
        type=parse_pixel,
        default=None,
        metavar="ROW,COL",
        help="Start pixel; skips the interactive window (requires --dst).",
    )
    parser.add_argument(
        "--dst",
        type=parse_pixel,
        default=None,
        metavar="ROW,COL",
        help="End pixel; skips the interactive window (requires --src).",
    )
    parser.add_argument(
        "--via",
        type=parse_pixel,
        action="append",
        default=None,
        metavar="ROW,COL",
        help="Intermediate waypoint, repeatable. Requires --src and --dst.",
    )
    parser.add_argument(
        "--export-contour",
        action="append",
        default=None,
        metavar="PATH",
        dest="export_contour",
        help="Export contour coordinates (.json, .csv, or .npy); repeatable.",
    )
    parser.add_argument(
        "--export-mask",
        default=None,
        metavar="PATH",
        dest="export_mask",
        help="Export binary segmentation mask (.png) for a closed contour.",
    )
    parser.add_argument(
        "--save-figures",
        metavar="DIR",
        default=None,
        dest="save_figures",
        help="Directory where figures are saved.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution (> 0) of the saved figures (default: 300).",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Disables the Dijkstra vs naive comparison figure.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Never open a window (headless: use with --src/--dst).",
    )

    args = parser.parse_args(argv)

    if (args.src is None) != (args.dst is None):
        parser.error("--src and --dst must be given together.")
    if args.via and args.src is None:
        parser.error("--via requires --src and --dst.")
    if args.no_show and args.src is None:
        parser.error("--no-show requires --src and --dst (there is nothing to click).")
    if not math.isfinite(args.sigma) or args.sigma < 0:
        parser.error("--sigma must be >= 0.")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be > 0.")
    if not math.isfinite(args.grad_threshold) or not (0.0 <= args.grad_threshold <= 1.0):
        parser.error("--grad-threshold must be in [0, 1].")
    if not math.isfinite(args.edge_weight) or not (0.0 <= args.edge_weight <= 1.0):
        parser.error("--edge-weight must be in [0, 1].")
    if args.edge_weight > 0 and args.edge_mode == "none":
        parser.error("--edge-weight > 0 requires --edge-mode laplacian or canny.")
    if not math.isfinite(args.direction_weight) or args.direction_weight < 0:
        parser.error("--direction-weight must be >= 0.")
    if args.dpi <= 0:
        parser.error("--dpi must be > 0.")
    if args.max_size < 0:
        parser.error("--max-size must be >= 0 (0 disables downscaling).")

    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.no_show:
        matplotlib.use("Agg", force=True)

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
        use_color=args.color,
        edge_mode=args.edge_mode,
        edge_weight=args.edge_weight,
        direction_weight=args.direction_weight,
        export_contour_paths=args.export_contour,
        export_mask_path=args.export_mask,
    )
    return 0 if path else 1


if __name__ == "__main__":
    sys.exit(main())
