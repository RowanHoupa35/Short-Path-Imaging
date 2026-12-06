"""
exporter.py — Export extracted contours (JSON, CSV, NumPy) and binary masks.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from skimage.draw import polygon
from skimage.io import imsave


def is_closed_contour(path: list[tuple[int, int]]) -> bool:
    """Returns True if `path` forms a closed loop of at least 3 edges."""
    return len(path) >= 4 and path[0] == path[-1]


def _ensure_parent(output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def export_contour_json(
    path: list[tuple[int, int]],
    output_path: str | Path,
    *,
    waypoints: list[tuple[int, int]] | None = None,
    image_shape: tuple[int, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Exports a contour as JSON with plain integer `[row, col]` coordinates."""
    dest = _ensure_parent(output_path)
    payload: dict[str, Any] = {
        "closed": is_closed_contour(path),
        "num_pixels": len(path),
        "contour": [[int(r), int(c)] for r, c in path],
    }
    if waypoints is not None:
        payload["waypoints"] = [[int(r), int(c)] for r, c in waypoints]
    if image_shape is not None:
        payload["image_shape"] = [int(image_shape[0]), int(image_shape[1])]
    if metadata is not None:
        payload["metadata"] = metadata

    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def export_contour_csv(path: list[tuple[int, int]], output_path: str | Path) -> Path:
    """Exports a contour as a CSV table with columns ``row,col``."""
    dest = _ensure_parent(output_path)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "col"])
        for r, c in path:
            writer.writerow([int(r), int(c)])
    return dest


def export_contour_npy(path: list[tuple[int, int]], output_path: str | Path) -> Path:
    """Exports a contour as an ``(N, 2)`` ``int32`` NumPy ``.npy`` array."""
    dest = _ensure_parent(output_path)
    arr = np.asarray([(int(r), int(c)) for r, c in path], dtype=np.int32).reshape((-1, 2))
    np.save(dest, arr)
    return dest


def export_contour(
    path: list[tuple[int, int]],
    output_path: str | Path,
    *,
    waypoints: list[tuple[int, int]] | None = None,
    image_shape: tuple[int, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Exports a contour by inferring the format from the file suffix.

    Supported extensions: ``.json``, ``.csv``, ``.npy``.
    """
    dest = Path(output_path)
    suffix = dest.suffix.lower()
    if suffix == ".json":
        return export_contour_json(
            path, dest, waypoints=waypoints, image_shape=image_shape, metadata=metadata
        )
    if suffix == ".csv":
        return export_contour_csv(path, dest)
    if suffix == ".npy":
        return export_contour_npy(path, dest)
    raise ValueError(
        f"Unsupported contour export format {suffix!r} for {dest}. Expected .json, .csv, or .npy."
    )


def contour_to_mask(
    path: list[tuple[int, int]],
    image_shape: tuple[int, int],
    *,
    require_closed: bool = True,
) -> np.ndarray:
    """
    Rasterizes a closed contour into a boolean binary segmentation mask.

    Uses ``skimage.draw.polygon`` to fill the interior and marks the contour
    boundary pixels explicitly so 1-pixel edges are preserved.
    """
    H, W = image_shape
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid image_shape {image_shape}: dimensions must be > 0.")
    if require_closed and not is_closed_contour(path):
        raise ValueError(
            "Binary mask export requires a closed contour "
            "(at least 4 pixels with path[0] == path[-1])."
        )
    if not path:
        return np.zeros((H, W), dtype=bool)

    coords = np.asarray([(int(r), int(c)) for r, c in path], dtype=np.intp)
    rows, cols = coords[:, 0], coords[:, 1]
    if np.any((rows < 0) | (rows >= H) | (cols < 0) | (cols >= W)):
        raise ValueError(f"Contour contains pixels outside image bounds {image_shape}.")

    mask = np.zeros((H, W), dtype=bool)
    rr, cc = polygon(rows, cols, shape=(H, W))
    mask[rr, cc] = True
    mask[rows, cols] = True
    return mask


def export_mask_png(
    path: list[tuple[int, int]],
    image_shape: tuple[int, int],
    output_path: str | Path,
    *,
    require_closed: bool = True,
) -> Path:
    """Exports a closed contour as a binary ``uint8`` (0 / 255) PNG mask."""
    mask = contour_to_mask(path, image_shape, require_closed=require_closed)
    dest = _ensure_parent(output_path)
    imsave(str(dest), (mask.astype(np.uint8) * 255), check_contrast=False)
    return dest
