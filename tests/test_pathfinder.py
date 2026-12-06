import json

import numpy as np
import pytest
from scipy import sparse

import src.pathfinder as pathfinder
from src.graph_builder import build_graph, pixel_to_node
from src.pathfinder import (
    check_pixel,
    dijkstra_from,
    find_path,
    find_path_multipoint,
    mean_pixel_cost,
    path_cost,
    path_edge_cost,
    path_from_predecessors,
    straight_line_multipoint,
    straight_line_path,
)


def test_straight_line_path_horizontal():
    path = straight_line_path((0, 0), (0, 4))
    assert path == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]


def test_straight_line_path_vertical():
    path = straight_line_path((0, 0), (4, 0))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


def test_straight_line_path_diagonal():
    path = straight_line_path((0, 0), (3, 3))
    assert path == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_straight_line_path_endpoints_included():
    src, dst = (2, 7), (9, 1)
    path = straight_line_path(src, dst)
    assert path[0] == src
    assert path[-1] == dst


def test_path_cost_sums_pixel_values():
    cost_map = np.array([[1.0, 2.0], [3.0, 4.0]])
    path = [(0, 0), (0, 1), (1, 1)]
    assert path_cost(cost_map, path) == pytest.approx(1.0 + 2.0 + 4.0)


def test_find_path_uniform_cost_map_is_straight_line():
    H, W = 5, 1
    cost_map = np.ones((H, W))
    graph = build_graph(cost_map, connectivity=4)

    path = find_path(graph, (0, 0), (4, 0), (H, W))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


def test_find_path_avoids_high_cost_region():
    """The optimal path must go around a high-cost wall rather than
    crossing it in a straight line, when a cheaper detour exists."""
    H, W = 5, 5
    cost_map = np.ones((H, W))
    cost_map[2, :] = 50.0  # costly horizontal wall in the middle, except one gap
    cost_map[2, 4] = 1.0  # opening on the right

    graph = build_graph(cost_map, connectivity=4)
    path = find_path(graph, (0, 0), (4, 0), (H, W))

    # The optimal path must not cross the costly wall directly
    # below the starting column.
    assert (2, 0) not in path
    straight = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    assert path_cost(cost_map, path) < path_cost(cost_map, straight)


def test_find_path_raises_when_unreachable():
    # Manual 2-node graph with no edge between them.
    graph = sparse.csr_matrix((2, 2))
    with pytest.raises(ValueError):
        find_path(graph, (0, 0), (0, 1), image_shape=(1, 2))


def test_find_path_multipoint_avoids_duplicate_junction():
    H, W = 1, 5
    cost_map = np.ones((H, W))
    graph = build_graph(cost_map, connectivity=4)

    waypoints = [(0, 0), (0, 2), (0, 4)]
    path = find_path_multipoint(graph, waypoints, (H, W))

    assert path == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    # The junction point (0, 2) must appear only once.
    assert path.count((0, 2)) == 1


def test_find_path_multipoint_requires_at_least_two_waypoints():
    graph = build_graph(np.ones((2, 2)), connectivity=4)
    with pytest.raises(ValueError):
        find_path_multipoint(graph, [(0, 0)], (2, 2))


# ---------------------------------------------------------------------------
# Bounds checking
# ---------------------------------------------------------------------------


def test_check_pixel_accepts_in_bounds():
    check_pixel((0, 0), (4, 5))
    check_pixel((3, 4), (4, 5))


@pytest.mark.parametrize("pixel", [(-1, 0), (0, -1), (4, 0), (0, 5), (4, 5)])
def test_check_pixel_rejects_out_of_bounds(pixel):
    with pytest.raises(ValueError, match="outside the image bounds"):
        check_pixel(pixel, (4, 5))


def test_find_path_rejects_column_equal_to_width():
    """Column W of row r has the same linear index as (r+1, 0): without an
    explicit bounds check it would silently return a wrong path."""
    H, W = 4, 4
    graph = build_graph(np.ones((H, W)), connectivity=4)

    with pytest.raises(ValueError, match="outside the image bounds"):
        find_path(graph, (1, 1), (1, W), (H, W))


# ---------------------------------------------------------------------------
# Reusable search tree (live-wire)
# ---------------------------------------------------------------------------


def test_path_from_predecessors_matches_find_path():
    rng = np.random.default_rng(1)
    cost_map = rng.uniform(0.1, 1.0, size=(12, 12))
    graph = build_graph(cost_map, connectivity=8)
    src = (0, 0)

    _, predecessors = dijkstra_from(graph, src, (12, 12))

    # One Dijkstra run must serve every destination.
    for dst in [(11, 11), (0, 11), (11, 0), (5, 7)]:
        assert path_from_predecessors(predecessors, src, dst, (12, 12)) == find_path(
            graph, src, dst, (12, 12)
        )


def test_dijkstra_from_returns_tree_covering_all_nodes():
    H, W = 5, 6
    graph = build_graph(np.ones((H, W)), connectivity=8)

    dist, predecessors = dijkstra_from(graph, (2, 3), (H, W))

    assert dist.shape == (H * W,)
    assert predecessors.shape == (H * W,)
    assert not np.isinf(dist).any()  # grid graph is fully connected


def test_path_from_predecessors_to_source_is_single_pixel():
    graph = build_graph(np.ones((4, 4)), connectivity=4)
    _, predecessors = dijkstra_from(graph, (1, 1), (4, 4))

    assert path_from_predecessors(predecessors, (1, 1), (1, 1), (4, 4)) == [(1, 1)]


# ---------------------------------------------------------------------------
# Cost metrics
# ---------------------------------------------------------------------------


def test_path_edge_cost_sums_edge_weights():
    cost_map = np.array([[0.2, 0.8], [0.4, 0.6]])
    path = [(0, 0), (0, 1)]

    assert path_edge_cost(cost_map, path) == pytest.approx((0.2 + 0.8) / 2)


def test_path_edge_cost_applies_diagonal_weight():
    cost_map = np.full((2, 2), 0.5)
    path = [(0, 0), (1, 1)]

    assert path_edge_cost(cost_map, path, diagonal_weight=2.0) == pytest.approx(1.0)


def test_path_edge_cost_of_single_pixel_is_zero():
    assert path_edge_cost(np.ones((3, 3)), [(1, 1)]) == 0.0


def test_path_edge_cost_matches_dijkstra_distance():
    """The metric reported to the user must be the one Dijkstra minimizes."""
    rng = np.random.default_rng(2)
    cost_map = rng.uniform(0.1, 1.0, size=(10, 10))
    graph = build_graph(cost_map, connectivity=8)
    src, dst = (0, 0), (9, 9)

    dist, _ = dijkstra_from(graph, src, (10, 10))
    path = find_path(graph, src, dst, (10, 10))

    assert path_edge_cost(cost_map, path) == pytest.approx(dist[pixel_to_node(*dst, 10)])


def test_mean_pixel_cost_is_length_independent():
    cost_map = np.full((4, 4), 0.25)
    short = [(0, 0), (0, 1)]
    long = [(0, 0), (0, 1), (0, 2), (0, 3)]

    assert mean_pixel_cost(cost_map, short) == pytest.approx(0.25)
    assert mean_pixel_cost(cost_map, long) == pytest.approx(0.25)


def test_mean_pixel_cost_of_empty_path_is_zero():
    assert mean_pixel_cost(np.ones((2, 2)), []) == 0.0


# ---------------------------------------------------------------------------
# Naive multi-waypoint baseline
# ---------------------------------------------------------------------------


def test_straight_line_multipoint_chains_segments():
    path = straight_line_multipoint([(0, 0), (0, 2), (0, 4)])

    assert path == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]


def test_straight_line_multipoint_does_not_duplicate_junctions():
    path = straight_line_multipoint([(0, 0), (3, 3), (6, 0)])

    assert path.count((3, 3)) == 1


def test_straight_line_multipoint_requires_two_points():
    with pytest.raises(ValueError):
        straight_line_multipoint([(0, 0)])


def test_straight_line_multipoint_visits_every_waypoint():
    waypoints = [(0, 0), (4, 2), (2, 7), (9, 9)]
    path = straight_line_multipoint(waypoints)

    for waypoint in waypoints:
        assert waypoint in path


@pytest.mark.parametrize(
    ("num_waypoints", "expected_calls"),
    [(2, 1), (3, 1), (4, 2), (5, 2), (6, 3)],
)
def test_find_path_multipoint_halves_dijkstra_runs(monkeypatch, num_waypoints, expected_calls):
    """On an undirected graph, k segments require only ceil(k / 2) Dijkstra runs."""
    rng = np.random.default_rng(7)
    cost_map = rng.uniform(0.1, 1.0, size=(10, 10))
    graph = build_graph(cost_map, connectivity=8)

    calls = {"n": 0}
    original = pathfinder.dijkstra_from

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(pathfinder, "dijkstra_from", counting)

    ring = [(1, 1), (1, 8), (8, 8), (8, 1), (1, 1), (4, 4)][:num_waypoints]
    full = find_path_multipoint(graph, ring, (10, 10))

    assert calls["n"] == expected_calls
    assert full[0] == ring[0]
    assert full[-1] == ring[-1]
    for wp in ring:
        assert wp in full
    # Edge cost must match summing pairwise independent optimal runs.
    expected_cost = sum(
        path_edge_cost(cost_map, find_path(graph, a, b, (10, 10)))
        for a, b in zip(ring, ring[1:], strict=False)
    )
    assert path_edge_cost(cost_map, full) == pytest.approx(expected_cost)


def test_returned_path_uses_plain_python_ints_for_json():
    graph = build_graph(np.ones((6, 6)), connectivity=8)
    path = find_path(graph, (0, 0), (5, 5), (6, 6))
    assert all(type(r) is int and type(c) is int for r, c in path)
    assert json.loads(json.dumps(path))[0] == [0, 0]


def test_dijkstra_from_rejects_mismatched_graph_shape():
    graph = build_graph(np.ones((4, 4)), connectivity=4)
    with pytest.raises(ValueError, match="Graph shape"):
        dijkstra_from(graph, (0, 0), (3, 3))


def test_path_from_predecessors_detects_cycle():
    # Node 1 -> 2 -> 1 forms a cycle that never reaches src 0.
    pred = np.array([-9999, 2, 1, 0], dtype=np.int32)
    with pytest.raises(ValueError, match="Cycle detected"):
        path_from_predecessors(pred, (0, 0), (0, 1), (1, 4))


def test_straight_line_4_connectivity_is_strictly_orthogonal_and_fair():
    """Regression: under --connectivity 4, Dijkstra must never cost more than
    the naive baseline on a uniform map."""
    cm = np.ones((15, 15))
    g4 = build_graph(cm, connectivity=4)
    p_dijkstra = find_path(g4, (0, 0), (10, 10), (15, 15))
    p_naive = straight_line_path((0, 0), (10, 10), connectivity=4)

    for (r0, c0), (r1, c1) in zip(p_naive, p_naive[1:], strict=False):
        assert abs(r1 - r0) + abs(c1 - c0) == 1

    assert path_edge_cost(cm, p_dijkstra) <= path_edge_cost(cm, p_naive) + 1e-12
    assert path_edge_cost(cm, p_naive) == pytest.approx(20.0)


def test_path_edge_cost_matches_dijkstra_with_direction_weight():
    rng = np.random.default_rng(11)
    cm = rng.uniform(0.1, 1.0, size=(8, 8))
    angles = rng.uniform(0, np.pi, size=(8, 8))
    unit_gr, unit_gc = np.cos(angles), np.sin(angles)
    mag = rng.uniform(0.0, 1.0, size=(8, 8))

    graph = build_graph(
        cm,
        connectivity=8,
        grad_unit=(unit_gr, unit_gc),
        grad_magnitude=mag,
        direction_weight=0.4,
    )
    src, dst = (0, 0), (7, 7)
    dist, _ = dijkstra_from(graph, src, (8, 8))
    path = find_path(graph, src, dst, (8, 8))

    measured = path_edge_cost(
        cm,
        path,
        grad_unit=(unit_gr, unit_gc),
        grad_magnitude=mag,
        direction_weight=0.4,
    )
    assert measured == pytest.approx(dist[pixel_to_node(*dst, 8)])


def test_path_edge_cost_rejects_non_adjacent_jump():
    with pytest.raises(ValueError, match="Non-adjacent"):
        path_edge_cost(np.ones((5, 5)), [(0, 0), (3, 3)])


def test_mean_pixel_cost_does_not_double_count_closed_endpoint():
    cm = np.array([[1.0, 0.2], [0.2, 0.2]])
    closed = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]
    assert mean_pixel_cost(cm, closed) == pytest.approx((1.0 + 0.2 + 0.2 + 0.2) / 4.0)
