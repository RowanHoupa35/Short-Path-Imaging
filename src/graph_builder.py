"""
graph_builder.py — Builds the grid graph from the cost map.

Each pixel (i, j) becomes a node with linear index i*W + j.
Weighted edges connect each pixel to its neighbors (4-connectivity or 8-connectivity).
The graph is stored as a sparse CSR matrix (scipy.sparse) to limit memory
consumption on large images.

Weighting convention:
    w(u -> v) = (cost[u] + cost[v]) / 2
This makes the cost symmetric and accounts for both endpoints of each edge.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

# Neighbor offsets, one direction per undirected edge pair
# (the graph is used with directed=False in scipy_dijkstra, which accepts
# either csr[i, j] or csr[j, i] — storing both directions would double
# memory and build time for no benefit).
_NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

_NEIGHBORS_4 = [(-1, 0), (0, -1)]

DIAGONAL_WEIGHT = 1.4142  # sqrt(2), the Euclidean step between diagonal pixels


def build_graph(
    cost_map: np.ndarray,
    connectivity: int = 8,
    diagonal_weight: float = DIAGONAL_WEIGHT,
) -> sparse.csr_matrix:
    """
    Builds the weighted grid graph from a cost map.

    For every neighbor offset the set of valid source pixels is a rectangle,
    so edges are generated with plain array slicing instead of a boolean mask
    over the whole image, and the three COO arrays are preallocated once
    instead of being concatenated. Both choices matter: a 8 Mpx image yields
    32 M edges, where each avoided temporary array costs hundreds of MB.

    Parameters
    ----------
    cost_map : np.ndarray, shape (H, W)
        Cost value of each pixel (float, in (0, 1]).
    connectivity : int
        4 (4-connectivity) or 8 (8-connectivity, default).
    diagonal_weight : float
        Multiplicative factor for diagonal edges (~= sqrt(2) to respect
        the Euclidean distance between diagonally adjacent pixel centers).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (N, N)
        Sparse adjacency matrix (N = H * W).
        G[u, v] = cost of the transition u -> v.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")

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

    # int32 halves the index memory; int64 only kicks in beyond 2^31 pixels.
    index_dtype = np.int32 if N <= np.iinfo(np.int32).max else np.int64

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
        dst_costs = cost_map[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        edge_cost = (src_costs + dst_costs) * 0.5

        # Extra weighting for diagonal edges
        if dr != 0 and dc != 0:
            edge_cost = edge_cost * diagonal_weight

        end = pos + count
        rows[pos:end] = u.ravel()
        cols[pos:end] = u.ravel() + linear_offset
        data[pos:end] = edge_cost.ravel()
        pos = end

    return sparse.csr_matrix((data, (rows, cols)), shape=(N, N))


def pixel_to_node(r: int, c: int, W: int) -> int:
    """Converts pixel (row, col) coordinates to a node index."""
    return r * W + c


def node_to_pixel(node: int, W: int) -> tuple[int, int]:
    """Converts a node index to (row, col) pixel coordinates."""
    return divmod(node, W)
