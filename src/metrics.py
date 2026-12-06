"""
metrics.py — Quantitative segmentation metrics and synthetic disc benchmark.

Evaluates an extracted closed contour against the exact analytical circle
(r = 90, centered at (128, 128)) in ``data/synthetic/disc.png`` using:
  - Dice similarity coefficient (DSC)
  - Intersection over Union (IoU / Jaccard index)
  - Discrete boundary Hausdorff distance (pixels)
  - Mean and maximum radial error against the analytical circle (pixels)

Run directly via:
    python -m src.metrics
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.metrics import hausdorff_distance
from skimage.segmentation import find_boundaries

from src.cost_map import (
    EdgeMode,
    compute_edge_cost_feature,
    compute_gradient_components,
    cost_map_from_gradient,
    load_image,
)
from src.exporter import contour_to_mask
from src.graph_builder import build_graph
from src.pathfinder import find_path_multipoint

DEFAULT_DISC_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "disc.png"
DISC_RADIUS = 90.0


def reference_disc_mask(
    shape: tuple[int, int] = (256, 256),
    center: tuple[float, float] | None = None,
    radius: float = DISC_RADIUS,
) -> np.ndarray:
    """
    Returns the exact ground-truth boolean mask matching ``generate_synthetic()``:
    ``(r - cy)**2 + (c - cx)**2 < radius**2``.
    """
    H, W = shape
    cy, cx = (H // 2, W // 2) if center is None else center
    rows, cols = np.ogrid[:H, :W]
    return np.asarray((rows - cy) ** 2 + (cols - cx) ** 2 < radius**2, dtype=bool)


def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Computes the Dice similarity coefficient in [0, 1]."""
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Mask shapes differ: {pred_mask.shape} vs {gt_mask.shape}.")
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    denom = int(pred.sum()) + int(gt.sum())
    if denom == 0:
        return 1.0
    intersection = int(np.logical_and(pred, gt).sum())
    return 2.0 * intersection / denom


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Computes the Intersection over Union (Jaccard index) in [0, 1]."""
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Mask shapes differ: {pred_mask.shape} vs {gt_mask.shape}.")
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    intersection = int(np.logical_and(pred, gt).sum())
    return intersection / union


def contour_hausdorff_distance(
    pred_path: list[tuple[int, int]],
    gt_mask: np.ndarray,
) -> float:
    """
    Symmetric Hausdorff distance (in pixels) between the rasterized predicted
    contour and the inner boundary of ``gt_mask``.
    """
    if not pred_path:
        raise ValueError("pred_path must not be empty.")
    gt_boundary = find_boundaries(np.asarray(gt_mask, dtype=bool), mode="inner")
    pred_boundary = np.zeros(gt_mask.shape, dtype=bool)
    for r, c in pred_path:
        pred_boundary[int(r), int(c)] = True
    return float(hausdorff_distance(pred_boundary, gt_boundary))


def radial_errors_to_circle(
    path: list[tuple[int, int]],
    center: tuple[float, float],
    radius: float,
) -> tuple[float, float]:
    """
    Returns ``(mean_abs_error, max_abs_error)`` in pixels between the contour
    points and the analytical circle of given ``center`` and ``radius``.
    """
    if not path:
        raise ValueError("path must not be empty.")
    pts = path[:-1] if len(path) > 1 and path[0] == path[-1] else path
    cy, cx = center
    coords = np.asarray(pts, dtype=np.float64)
    dists = np.hypot(coords[:, 0] - cy, coords[:, 1] - cx)
    errors = np.abs(dists - radius)
    return float(errors.mean()), float(errors.max())


def evaluate_disc(
    disc_path: str | Path = DEFAULT_DISC_PATH,
    *,
    radius: float = DISC_RADIUS,
    sigma: float = 1.5,
    alpha: float = 8.0,
    connectivity: int = 8,
    edge_mode: EdgeMode = "none",
    edge_weight: float = 0.0,
    direction_weight: float = 0.0,
) -> dict[str, float]:
    """
    Segments ``disc.png`` from four cardinal anchor points and returns
    quantitative accuracy metrics against the ground-truth disc (r = 90).
    """
    gray = load_image(str(disc_path))
    H, W = gray.shape
    cy, cx = H // 2, W // 2
    r_int = round(radius)
    waypoints = [
        (cy - r_int, cx),
        (cy, cx + r_int),
        (cy + r_int, cx),
        (cy, cx - r_int),
        (cy - r_int, cx),
    ]

    grad, ugr, ugc = compute_gradient_components(gray, sigma=sigma)
    edge_feat = (
        compute_edge_cost_feature(gray, mode=edge_mode, sigma=sigma)
        if edge_mode != "none" and edge_weight > 0.0
        else None
    )
    cost_map = cost_map_from_gradient(
        grad, alpha=alpha, edge_feature=edge_feat, edge_weight=edge_weight
    )
    graph = build_graph(
        cost_map,
        connectivity=connectivity,
        grad_unit=(ugr, ugc) if direction_weight > 0.0 else None,
        grad_magnitude=grad if direction_weight > 0.0 else None,
        direction_weight=direction_weight,
    )
    contour = find_path_multipoint(graph, waypoints, (H, W))

    gt_mask = reference_disc_mask((H, W), center=(cy, cx), radius=radius)
    pred_mask = contour_to_mask(contour, (H, W))
    mean_rad_err, max_rad_err = radial_errors_to_circle(contour, (cy, cx), radius)

    return {
        "contour_pixels": float(len(contour)),
        "dice": dice_coefficient(pred_mask, gt_mask),
        "iou": iou_score(pred_mask, gt_mask),
        "hausdorff_px": contour_hausdorff_distance(contour, gt_mask),
        "mean_radial_err_px": mean_rad_err,
        "max_radial_err_px": max_rad_err,
    }


def main() -> None:
    print("Quantitative evaluation on data/synthetic/disc.png (exact circle r = 90 px):")
    results: list[tuple[str, dict[str, float]]] = [
        ("Sobel (default, 8-conn)", evaluate_disc()),
        (
            "Sobel + LoG zero-crossing",
            evaluate_disc(edge_mode="laplacian", edge_weight=0.25),
        ),
        ("Sobel + Canny", evaluate_disc(edge_mode="canny", edge_weight=0.25)),
        ("Sobel + grad direction", evaluate_disc(direction_weight=0.3)),
        ("Sobel (4-conn)", evaluate_disc(connectivity=4)),
    ]
    for label, m in results:
        print(
            f"  {label:<27} | Dice={m['dice']:.4f} | IoU={m['iou']:.4f} | "
            f"Hausdorff={m['hausdorff_px']:.2f} px | "
            f"radial err={m['mean_radial_err_px']:.2f} px (max {m['max_radial_err_px']:.2f} px)"
        )


if __name__ == "__main__":
    main()
