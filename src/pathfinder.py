"""
pathfinder.py — Shortest-path search in the pixel graph.

Dijkstra is run with scipy.sparse.csgraph, which is vectorized and handles
multi-megapixel grids comfortably.

A single run from a source pixel yields the *whole* shortest-path tree
(`dijkstra_from`). Reconstructing the path towards any destination is then a
pointer walk costing microseconds (`path_from_predecessors`) — this is what
makes real-time live-wire possible: one Dijkstra per anchor, not one per
mouse move.

For multi-waypoint chains on undirected graphs, `find_path_multipoint` roots
one search tree at every second waypoint (`waypoints[1::2]`), halving the
number of Dijkstra runs from k to ceil(k / 2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

from src.graph_builder import DIAGONAL_WEIGHT, node_to_pixel, pixel_to_node


def _check_graph_shape(graph: csr_matrix, image_shape: tuple[int, int]) -> None:
    """Ensures that `graph` matches `image_shape` (H * W nodes)."""
    H, W = image_shape
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid image_shape {image_shape}: dimensions must be > 0.")
    expected = (H * W, H * W)
    if graph.shape != expected:
        raise ValueError(
            f"Graph shape {graph.shape} does not match image_shape {image_shape} "
            f"(expected {expected})."
        )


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
        raise ValueError(f"Pixel {pixel} is outside the image bounds (height={H}, width={W}).")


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
    _check_graph_shape(graph, image_shape)
    check_pixel(src_pixel, image_shape)
    _, W = image_shape
    src_node = pixel_to_node(*src_pixel, W)

    # directed=False -> undirected graph (each edge is stored once only)
    dist, predecessors = scipy_dijkstra(
        graph,
        directed=False,
        indices=src_node,
        return_predecessors=True,
    )
    return dist, predecessors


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
        Ordered sequence of plain Python ``(int, int)`` pixel tuples forming
        the optimal path.

    Raises
    ------
    ValueError
        If a pixel is out of bounds, if a cycle is detected, or if no path exists.
    """
    H, W = image_shape
    if predecessors.shape != (H * W,):
        raise ValueError(
            f"predecessors length {predecessors.shape} does not match "
            f"image_shape {image_shape} (expected ({H * W},))."
        )
    check_pixel(src_pixel, image_shape)
    check_pixel(dst_pixel, image_shape)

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

    Raises
    ------
    ValueError
        If the graph shape mismatches, a pixel is out of bounds, or no path
        exists between src and dst.
    """
    _check_graph_shape(graph, image_shape)
    check_pixel(src_pixel, image_shape)
    check_pixel(dst_pixel, image_shape)
    if src_pixel == dst_pixel:
        return [(int(src_pixel[0]), int(src_pixel[1]))]

    _, W = image_shape
    dst_node = pixel_to_node(*dst_pixel, W)

    dist_matrix, predecessors = dijkstra_from(graph, src_pixel, image_shape)

    if np.isinf(dist_matrix[dst_node]):
        raise ValueError(
            f"No path between {src_pixel} and {dst_pixel}. Check the graph connectivity."
        )

    return path_from_predecessors(predecessors, src_pixel, dst_pixel, image_shape)


def find_path_multipoint(
    graph: csr_matrix,
    waypoints: list[tuple[int, int]],
    image_shape: tuple[int, int],
) -> list[tuple[int, int]]:
    """
    Computes the optimal path passing through an ordered list of waypoints.

    Because the pixel graph is undirected, a single Dijkstra tree rooted at
    ``waypoints[i]`` yields both the incoming segment ``waypoints[i-1] ->
    waypoints[i]`` (reversed) and the outgoing segment ``waypoints[i] ->
    waypoints[i+1]``. Rooting searches at odd waypoint indices therefore cuts
    the number of Dijkstra runs in half: ``ceil((len(waypoints) - 1) / 2)``
    while keeping only one search tree in memory at a time.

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
    _check_graph_shape(graph, image_shape)
    for wp in waypoints:
        check_pixel(wp, image_shape)

    if len(waypoints) == 2:
        return find_path(graph, waypoints[0], waypoints[1], image_shape)

    _, W = image_shape
    full_path: list[tuple[int, int]] = []
    cached_root: tuple[int, int] | None = None
    cached_dist: np.ndarray | None = None
    cached_pred: np.ndarray | None = None

    def _get_tree(root: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        nonlocal cached_root, cached_dist, cached_pred
        if cached_root != root or cached_dist is None or cached_pred is None:
            cached_dist, cached_pred = dijkstra_from(graph, root, image_shape)
            cached_root = root
        return cached_dist, cached_pred

    for i in range(len(waypoints) - 1):
        start, end = waypoints[i], waypoints[i + 1]
        if start == end:
            segment = [(int(start[0]), int(start[1]))]
        elif i % 2 == 0:
            # Root at `end` (odd index) so segment i+1 can reuse the same tree.
            dist, pred = _get_tree(end)
            if np.isinf(dist[pixel_to_node(*start, W)]):
                raise ValueError(
                    f"No path between {start} and {end}. Check the graph connectivity."
                )
            segment = path_from_predecessors(pred, end, start, image_shape)[::-1]
        else:
            dist, pred = _get_tree(start)
            if np.isinf(dist[pixel_to_node(*end, W)]):
                raise ValueError(
                    f"No path between {start} and {end}. Check the graph connectivity."
                )
            segment = path_from_predecessors(pred, start, end, image_shape)

        full_path.extend(segment if i == 0 else segment[1:])

    return full_path


def straight_line_path(
    src_pixel: tuple[int, int],
    dst_pixel: tuple[int, int],
    connectivity: int = 8,
) -> list[tuple[int, int]]:
    """
    Returns the pixels of a discrete straight (Bresenham) segment between
    ``src_pixel`` and ``dst_pixel``.

    Parameters
    ----------
    src_pixel, dst_pixel : (row, col)
    connectivity : {4, 8}
        Must match the graph connectivity so the naive baseline is a valid
        path in the same graph (default: 8).
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")

    r0, c0 = int(src_pixel[0]), int(src_pixel[1])
    r1, c1 = int(dst_pixel[0]), int(dst_pixel[1])

    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1

    points: list[tuple[int, int]] = []
    r, c = r0, c0

    if connectivity == 8:
        err = dr - dc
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

    # 4-connected integer Bresenham walk: each step moves along row OR col only,
    # picking whichever orthogonal move stays closest to the geometric segment.
    err = 0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e_row = err - dc
        e_col = err + dr
        if r == r1:
            c += sc
            err = e_col
        elif c == c1:
            r += sr
            err = e_row
        elif abs(e_row) <= abs(e_col):
            r += sr
            err = e_row
        else:
            c += sc
            err = e_col
    return points


def straight_line_multipoint(
    waypoints: list[tuple[int, int]],
    connectivity: int = 8,
) -> list[tuple[int, int]]:
    """
    Chains `straight_line_path` through an ordered list of waypoints.

    This is the fair naive baseline: same waypoints and same graph connectivity
    as Dijkstra, so comparing edge costs is mathematically valid.
    """
    if len(waypoints) < 2:
        raise ValueError("At least two points are required.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")

    full_path: list[tuple[int, int]] = []
    for i, (start, end) in enumerate(zip(waypoints, waypoints[1:], strict=False)):
        segment = straight_line_path(start, end, connectivity=connectivity)
        full_path.extend(segment if i == 0 else segment[1:])
    return full_path


def path_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
) -> float:
    """
    Computes the total cost of a path as the sum of the costs of the
    pixels it traverses.

    Note this is *not* the quantity Dijkstra minimizes (see `path_edge_cost`).
    """
    return float(sum(cost_map[r, c] for r, c in path))


def path_edge_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
    diagonal_weight: float = DIAGONAL_WEIGHT,
    *,
    grad_unit: tuple[np.ndarray, np.ndarray] | None = None,
    grad_magnitude: np.ndarray | None = None,
    direction_weight: float = 0.0,
) -> float:
    """
    Computes the cost of a path under the exact metric Dijkstra minimizes:
    the sum of traversed edge weights, including diagonal scaling and the
    optional gradient-direction alignment term.

    Raises
    ------
    ValueError
        If two consecutive pixels in `path` are not 8-adjacent.
    """
    use_dir = direction_weight > 0.0 and grad_unit is not None
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        dr = r1 - r0
        dc = c1 - c0
        cheb = max(abs(dr), abs(dc))
        if cheb == 0:
            continue
        if cheb > 1:
            raise ValueError(f"Non-adjacent consecutive pixels in path: {(r0, c0)} -> {(r1, c1)}.")
        step = (float(cost_map[r0, c0]) + float(cost_map[r1, c1])) * 0.5
        if use_dir and grad_unit is not None:
            unit_gr, unit_gc = grad_unit
            step_norm = math.hypot(dr, dc)
            sr, sc = dr / step_norm, dc / step_norm
            align_src = abs(float(unit_gr[r0, c0]) * sr + float(unit_gc[r0, c0]) * sc)
            align_dst = abs(float(unit_gr[r1, c1]) * sr + float(unit_gc[r1, c1]) * sc)
            if grad_magnitude is not None:
                align_src *= float(grad_magnitude[r0, c0])
                align_dst *= float(grad_magnitude[r1, c1])
            step += direction_weight * 0.5 * (align_src + align_dst)
        if dr != 0 and dc != 0:
            step *= diagonal_weight
        total += step
    return float(total)


def mean_pixel_cost(
    cost_map: np.ndarray,
    path: list[tuple[int, int]],
) -> float:
    """
    Average cost per pixel along a path (length-independent).

    For closed contours (``len(path) > 1 and path[0] == path[-1]``), the
    repeated closing endpoint is counted only once.
    """
    if not path:
        return 0.0
    effective = path[:-1] if len(path) > 1 and path[0] == path[-1] else path
    return path_cost(cost_map, effective) / len(effective)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _reconstruct_path(
    predecessors: np.ndarray,
    src: int,
    dst: int,
) -> list[int]:
    """Walks the predecessor array back from dst to src."""
    path: list[int] = []
    current = int(dst)
    target = int(src)
    max_steps = len(predecessors)

    while current != target:
        if current < 0:
            raise ValueError("Path not found — invalid predecessor.")
        if len(path) >= max_steps:
            raise ValueError("Cycle detected in predecessor array.")
        path.append(current)
        current = int(predecessors[current])
    path.append(target)
    path.reverse()
    return path
