"""
graph_builder.py — Builds the grid graph from the cost map.

Each pixel (i, j) becomes a node with linear index i*W + j.
Weighted edges connect each pixel to its neighbors (4-connectivity or 8-connectivity).
The graph is stored as a sparse CSR matrix (scipy.sparse) to limit memory
consumption on large images.

Weighting convention:
    w(u, v) = ((cost[u] + cost[v]) / 2 + direction_weight * f_D(u, v)) * d(u, v)
where d(u, v) is 1 for orthogonal steps and `diagonal_weight` (sqrt(2)) for
diagonal steps, and f_D(u, v) optionally penalizes stepping across the local
gradient direction (symmetric mod pi so the graph stays undirected).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse

# Neighbor offsets, one direction per undirected edge pair
# (the graph is used with directed=False in scipy_dijkstra, which accepts
# either csr[i, j] or csr[j, i] — storing both directions would double
# memory and build time for no benefit).
_NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

_NEIGHBORS_4 = [(-1, 0), (0, -1)]

DIAGONAL_WEIGHT = math.sqrt(2.0)


def build_graph(
    cost_map: np.ndarray,
    connectivity: int = 8,
    diagonal_weight: float = DIAGONAL_WEIGHT,
    *,
    grad_unit: tuple[np.ndarray, np.ndarray] | None = None,
    grad_magnitude: np.ndarray | None = None,
    direction_weight: float = 0.0,
) -> sparse.csr_matrix:
    """
    Builds the weighted undirected grid graph from a cost map.

    For every neighbor offset the set of valid source pixels is a rectangle,
    so edges are generated with plain array slicing instead of a boolean mask
    over the whole image, and the three COO arrays are preallocated once
    instead of being concatenated. Both choices matter: an 8 Mpx image yields
    32 M edges, where each avoided temporary array costs hundreds of MB.

    Parameters
    ----------
    cost_map : np.ndarray, shape (H, W)
        Non-negative finite cost value of each pixel (typically in (0, 1]).
    connectivity : int
        4 (4-connectivity) or 8 (8-connectivity, default).
    diagonal_weight : float
        Positive multiplicative factor for diagonal edges (default: sqrt(2)).
    grad_unit : tuple[np.ndarray, np.ndarray], optional
        Unit gradient vector components ``(unit_gr, unit_gc)`` matching
        ``cost_map.shape``. Used when ``direction_weight > 0`` to penalize
        transitions aligned with the gradient (i.e. crossing an edge
        orthogonally rather than following its tangent).
    grad_magnitude : np.ndarray, optional
        Normalized gradient magnitude in [0, 1] used to damp the direction
        penalty in flat homogeneous regions where orientation is noise.
    direction_weight : float
        Non-negative weight for the gradient-direction penalty term.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (N, N)
        Sparse adjacency matrix (N = H * W), storing each undirected edge once.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if cost_map.ndim != 2:
        raise ValueError(f"cost_map must be a 2D array, got shape {cost_map.shape}.")
    if cost_map.size == 0:
        raise ValueError("cost_map must not be empty.")
    if not np.all(np.isfinite(cost_map)) or np.any(cost_map < 0):
        raise ValueError("cost_map values must be finite and >= 0.")
    if not math.isfinite(diagonal_weight) or diagonal_weight <= 0:
        raise ValueError(f"diagonal_weight must be finite and > 0, got {diagonal_weight}.")
    if not math.isfinite(direction_weight) or direction_weight < 0:
        raise ValueError(f"direction_weight must be finite and >= 0, got {direction_weight}.")

    use_dir = direction_weight > 0.0 and grad_unit is not None
    if grad_unit is not None:
        unit_gr, unit_gc = grad_unit
        if unit_gr.shape != cost_map.shape or unit_gc.shape != cost_map.shape:
            raise ValueError("grad_unit arrays must match cost_map.shape.")
    if grad_magnitude is not None and grad_magnitude.shape != cost_map.shape:
        raise ValueError("grad_magnitude must match cost_map.shape.")

    H, W = cost_map.shape
    N = H * W

    neighbors = _NEIGHBORS_8 if connectivity == 8 else _NEIGHBORS_4

    # For each offset, the valid source pixels form a rectangle [r0:r1, c0:c1].
    spans = []
    total_edges = 0
    for dr, dc in neighbors:
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        count = max(0, r1 - r0) * max(0, c1 - c0)
        spans.append((dr, dc, r0, r1, c0, c1, count))
        total_edges += count

    # int32 halves index memory; check BOTH node indices (N) and CSR indptr
    # (which reaches total_edges ~= 4*N in 8-connectivity).
    max_int32 = int(np.iinfo(np.int32).max)
    index_dtype: type[np.int32] | type[np.int64] = (
        np.int32 if max(N, total_edges) <= max_int32 else np.int64
    )

    rows = np.empty(total_edges, dtype=index_dtype)
    cols = np.empty(total_edges, dtype=index_dtype)
    data = np.empty(total_edges, dtype=np.float64)

    pos = 0
    for dr, dc, r0, r1, c0, c1, count in spans:
        if count == 0:
            continue

        # Source node indices of the rectangle, as a (h, w) array.
        u = np.add.outer(
            np.arange(r0, r1, dtype=index_dtype) * W,
            np.arange(c0, c1, dtype=index_dtype),
        )

        # The neighbor is a constant offset away in the flattened layout.
        linear_offset = dr * W + dc

        # Edge cost = average of the costs of both endpoint pixels.
        src_costs = cost_map[r0:r1, c0:c1]
        dst_costs = cost_map[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        edge_cost = (src_costs + dst_costs) * 0.5

        if use_dir and grad_unit is not None:
            unit_gr, unit_gc = grad_unit
            step_norm = math.hypot(dr, dc)
            sr, sc = dr / step_norm, dc / step_norm
            align_src = np.abs(unit_gr[r0:r1, c0:c1] * sr + unit_gc[r0:r1, c0:c1] * sc)
            align_dst = np.abs(
                unit_gr[r0 + dr : r1 + dr, c0 + dc : c1 + dc] * sr
                + unit_gc[r0 + dr : r1 + dr, c0 + dc : c1 + dc] * sc
            )
            if grad_magnitude is not None:
                align_src = align_src * grad_magnitude[r0:r1, c0:c1]
                align_dst = align_dst * grad_magnitude[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            edge_cost = edge_cost + direction_weight * 0.5 * (align_src + align_dst)

        # Extra weighting for diagonal edges
        if dr != 0 and dc != 0:
            edge_cost = edge_cost * diagonal_weight

        end = pos + count
        flat_u = u.ravel()
        rows[pos:end] = flat_u
        cols[pos:end] = flat_u + linear_offset
        data[pos:end] = edge_cost.ravel()
        pos = end

    return sparse.csr_matrix((data, (rows, cols)), shape=(N, N))


def pixel_to_node(r: int, c: int, W: int) -> int:
    """Converts pixel (row, col) coordinates to a node index."""
    return int(r) * int(W) + int(c)


def node_to_pixel(node: int, W: int) -> tuple[int, int]:
    """Converts a node index to (row, col) pixel coordinates."""
    r, c = divmod(int(node), int(W))
    return (r, c)
