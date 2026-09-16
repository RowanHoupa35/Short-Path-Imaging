"""
pathfinder.py — Shortest-path search in the pixel graph.

Dijkstra is run with scipy.sparse.csgraph, which is vectorized and handles
multi-megapixel grids comfortably.

A single run from a source pixel yields the *whole* shortest-path tree
(`dijkstra_from`). Reconstructing the path towards any destination is then a
pointer walk costing microseconds (`path_from_predecessors`) — this is what
makes real-time live-wire possible: one Dijkstra per anchor, not one per
mouse move.

`find_path` wraps both for the simple one-shot case.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

from src.graph_builder import DIAGONAL_WEIGHT, node_to_pixel, pixel_to_node


def check_pixel(pixel: tuple[int, int], image_shape: tuple[int, int]) -> None:
    """
    Validates that a pixel lies inside the image.

    Without this check an out-of-range column silently wraps onto the next row
    (column W of row r is the linear index of row r+1, column 0), which yields
    a plausible-looking but wrong path instead of an error.

    Raises
    ------
    ValueError
        If the pixel is outside the image bounds.
    """
    r, c = pixel
    H, W = image_shape
    if not (0 <= r < H and 0 <= c < W):
        raise ValueError(
            f"Pixel {pixel} is outside the image bounds (height={H}, width={W})."
        )


def dijkstra_from(
    graph: csr_matrix,
    src_pixel: tuple[int, int],
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Runs Dijkstra once from a source pixel and returns the full search tree.

    Parameters
    ----------
    graph : scipy.sparse.csr_matrix, shape (N, N)
        Weighted grid graph (output of graph_builder.build_graph).
    src_pixel : (row, col)
        Starting pixel.
    image_shape : (H, W)

    Returns
    -------
    (dist_matrix, predecessors) : (np.ndarray, np.ndarray)
        Both of length N. Feed them to `path_from_predecessors` to extract
        the path towards any destination without recomputing anything.
    """
    check_pixel(src_pixel, image_shape)
    _, W = image_shape
    src_node = pixel_to_node(*src_pixel, W)

    # directed=False -> undirected graph (each edge is stored once only)
    return scipy_dijkstra(
        graph,
        directed=False,
        indices=src_node,
        return_predecessors=True,
    )


def path_from_predecessors(
    predecessors: np.ndarray,
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    image_shape: tuple[int, int],
) -> list[tuple[int, int]]:
    """
    Extracts the path src -> dst from a precomputed predecessor array.

    Parameters
    ----------
    predecessors : np.ndarray
        Second output of `dijkstra_from`, computed from `src_pixel`.
    src_pixel, dst_pixel : (row, col)
    image_shape : (H, W)

    Returns
    -------
    list of (row, col)
        Ordered sequence of pixels forming the optimal path.

    Raises
    ------
    ValueError
        If a pixel is out of bounds, or if no path exists.
    """
    check_pixel(src_pixel, image_shape)
    check_pixel(dst_pixel, image_shape)
    _, W = image_shape

    src_node = pixel_to_node(*src_pixel, W)
    dst_node = pixel_to_node(*dst_pixel, W)

    path_nodes = _reconstruct_path(predecessors, src_node, dst_node)
    return [node_to_pixel(n, W) for n in path_nodes]


def find_path(
    graph: csr_matrix,
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    image_shape: tuple[int, int],
) -> list[tuple[int, int]]:
    """
    Computes the shortest path (Dijkstra) between two pixels.

    Parameters
    ----------
    graph : scipy.sparse.csr_matrix, shape (N, N)
        Weighted grid graph (output of graph_builder.build_graph).
    src_pixel : (row, col)
        Starting pixel.
    dst_pixel : (row, col)
        Destination pixel.
    image_shape : (H, W)
        Image dimensions (needed for node <-> pixel conversion).

    Returns
    -------
    list of (row, col)
        Ordered sequence of pixels forming the optimal path.

    Raises
    ------
    ValueError
        If a pixel is out of bounds, or if no path exists between src and dst.
    """
    check_pixel(dst_pixel, image_shape)
    _, W = image_shape
    dst_node = pixel_to_node(*dst_pixel, W)

    dist_matrix, predecessors = dijkstra_from(graph, src_pixel, image_shape)

    if np.isinf(dist_matrix[dst_node]):
        raise ValueError(
            f"No path between {src_pixel} and {dst_pixel}. "
            "Check the graph connectivity."
        )

    return path_from_predecessors(predecessors, src_pixel, dst_pixel, image_shape)


def find_path_multipoint(
    graph: csr_matrix,
    waypoints: list[tuple[int, int]],
    image_shape: tuple[int, int],
) -> list[tuple[int, int]]:
    """
    Computes the optimal path passing through an ordered list of waypoints.

    Chains calls to `find_path` between each pair of consecutive points.

    Parameters
    ----------
    graph : scipy.sparse.csr_matrix
    waypoints : list of (row, col)
        At least two points. The path connects waypoints[0] -> waypoints[1] -> ...
    image_shape : (H, W)

    Returns
    -------
    list of (row, col)
        Concatenated path (without duplicating the junction points).
    """
    if len(waypoints) < 2:
        raise ValueError("At least two points are required.")

    full_path: list[tuple[int, int]] = []
    for i in range(len(waypoints) - 1):
        segment = find_path(graph, waypoints[i], waypoints[i + 1], image_shape)
        if i == 0:
            full_path.extend(segment)
        else:
            full_path.extend(segment[1:])  # avoids duplicating the junction point

    return full_path


def straight_line_path(
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
) -> list[tuple[int, int]]:
    """
    Returns the pixels of the straight (Bresenham) segment between src and dst.
    Used as the "naive" reference path for comparison.
    """
    r0, c0 = src_pixel
    r1, c1 = dst_pixel

    points = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    r, c = r0, c0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc

    return points


def straight_line_multipoint(
    waypoints: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """
    Chains `straight_line_path` through an ordered list of waypoints.

    This is the fair naive baseline: comparing a multi-waypoint Dijkstra
    contour against a single S->D segment would penalize the optimizer for
    detours the user explicitly asked for.

    Parameters
    ----------
    waypoints : list of (row, col)
        At least two points.

    Returns
    -------
    list of (row, col)
        Concatenated segments, junction pixels included only once.
    """
    if len(waypoints) < 2:
        raise ValueError("At least two points are required.")

    full_path: list[tuple[int, int]] = []
    for i, (start, end) in enumerate(zip(waypoints, waypoints[1:], strict=False)):
        segment = straight_line_path(start, end)
        full_path.extend(segment if i == 0 else segment[1:])
    return full_path


def path_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
) -> float:
    """
    Computes the total cost of a path as the sum of the costs of the
    pixels it traverses.

    Note this is *not* the quantity Dijkstra minimizes (see `path_edge_cost`):
    it ignores the diagonal penalty and counts endpoints once each. It stays
    useful as a plain "how expensive are the pixels I walked on" measure.

    Parameters
    ----------
    cost_map : np.ndarray, shape (H, W)
    path : list of (row, col)

    Returns
    -------
    float
    """
    return float(sum(cost_map[r, c] for r, c in path))


def path_edge_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
    diagonal_weight: float = DIAGONAL_WEIGHT,
) -> float:
    """
    Computes the cost of a path under the metric Dijkstra actually minimizes:
    the sum of the edge weights (cost[u] + cost[v]) / 2, with diagonal steps
    scaled by `diagonal_weight`.

    This is the fair basis for comparing two paths of different lengths, since
    it is the objective the optimizer works on.

    Parameters
    ----------
    cost_map : np.ndarray, shape (H, W)
    path : list of (row, col)
    diagonal_weight : float
        Must match the value passed to `build_graph`.

    Returns
    -------
    float
        0.0 for a path of fewer than two pixels (no edge traversed).
    """
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        step = (cost_map[r0, c0] + cost_map[r1, c1]) / 2.0
        if r0 != r1 and c0 != c1:
            step *= diagonal_weight
        total += step
    return float(total)


def mean_pixel_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
) -> float:
    """
    Average cost per pixel along a path.

    Length-independent, so it answers "did this path stay on edges?" without
    rewarding whichever path happens to be shorter.
    """
    if not path:
        return 0.0
    return path_cost(cost_map, path) / len(path)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _reconstruct_path(
    predecessors: np.ndarray,
    src: int,
    dst: int,
) -> list[int]:
    """Walks the predecessor array back from dst to src."""
    path = []
    current = dst
    while current != src:
        if current < 0:
            raise ValueError("Path not found — invalid predecessor.")
        path.append(current)
        current = predecessors[current]
    path.append(src)
    path.reverse()
    return path
