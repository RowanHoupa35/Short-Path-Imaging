import math

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra

from src.graph_builder import DIAGONAL_WEIGHT, build_graph, node_to_pixel, pixel_to_node


def test_pixel_to_node_and_back_roundtrip():
    W = 7
    for r, c in [(0, 0), (3, 4), (6, 6)]:
        node = pixel_to_node(r, c, W)
        assert node_to_pixel(node, W) == (r, c)


def test_pixel_to_node_matches_row_major_layout():
    W = 5
    assert pixel_to_node(0, 0, W) == 0
    assert pixel_to_node(0, 4, W) == 4
    assert pixel_to_node(1, 0, W) == 5
    assert pixel_to_node(2, 3, W) == 13


def test_build_graph_invalid_connectivity_raises():
    cost_map = np.ones((3, 3))
    with pytest.raises(ValueError):
        build_graph(cost_map, connectivity=6)


def test_build_graph_shape():
    H, W = 4, 5
    cost_map = np.ones((H, W))
    graph = build_graph(cost_map, connectivity=4)
    assert graph.shape == (H * W, H * W)


def test_build_graph_4_connectivity_edge_count_no_duplicates():
    H, W = 4, 5
    cost_map = np.ones((H, W))
    graph = build_graph(cost_map, connectivity=4)

    # Each undirected edge must be stored exactly once:
    # H*(W-1) horizontal edges + (H-1)*W vertical edges.
    expected_edges = H * (W - 1) + (H - 1) * W
    assert graph.nnz == expected_edges


def test_build_graph_8_connectivity_edge_count_no_duplicates():
    H, W = 4, 5
    cost_map = np.ones((H, W))
    graph = build_graph(cost_map, connectivity=8)

    horizontal_vertical = H * (W - 1) + (H - 1) * W
    diagonal = 2 * (H - 1) * (W - 1)
    expected_edges = horizontal_vertical + diagonal
    assert graph.nnz == expected_edges


def test_build_graph_edge_weight_is_average_of_endpoint_costs():
    cost_map = np.array([[0.2, 0.8], [0.4, 0.6]])
    graph = build_graph(cost_map, connectivity=4)

    u = pixel_to_node(0, 0, W=2)
    v = pixel_to_node(0, 1, W=2)
    expected_weight = (cost_map[0, 0] + cost_map[0, 1]) / 2.0

    # The edge is only stored in one direction (see the comment in
    # graph_builder.py): we accept either graph[u, v] or graph[v, u].
    stored_weight = graph[u, v] if graph[u, v] != 0 else graph[v, u]
    assert stored_weight == pytest.approx(expected_weight)


def test_build_graph_diagonal_weight_applied():
    cost_map = np.full((2, 2), 0.5)
    graph = build_graph(cost_map, connectivity=8, diagonal_weight=1.4142)

    u = pixel_to_node(0, 0, W=2)
    v = pixel_to_node(1, 1, W=2)  # diagonal neighbor
    expected_weight = ((0.5 + 0.5) / 2.0) * 1.4142

    stored_weight = graph[u, v] if graph[u, v] != 0 else graph[v, u]
    assert stored_weight == pytest.approx(expected_weight)


def test_build_graph_undirected_dijkstra_is_symmetric():
    """Even when each edge is only stored in one direction, scipy_dijkstra
    with directed=False must produce symmetric distances."""
    rng = np.random.default_rng(0)
    cost_map = rng.uniform(0.1, 1.0, size=(6, 6))
    graph = build_graph(cost_map, connectivity=8)

    node_a = pixel_to_node(0, 0, W=6)
    node_b = pixel_to_node(5, 5, W=6)

    dist_from_a = scipy_dijkstra(graph, directed=False, indices=node_a)
    dist_from_b = scipy_dijkstra(graph, directed=False, indices=node_b)

    assert dist_from_a[node_b] == pytest.approx(dist_from_b[node_a])


def test_diagonal_weight_is_exact_sqrt_two():
    assert DIAGONAL_WEIGHT == pytest.approx(math.sqrt(2.0), rel=1e-15)


@pytest.mark.parametrize(
    "bad_cost",
    [
        np.ones((3,)),
        np.ones((0, 3)),
        np.array([[1.0, -0.1], [0.5, 0.5]]),
        np.array([[1.0, np.nan], [0.5, 0.5]]),
        np.array([[1.0, np.inf], [0.5, 0.5]]),
    ],
)
def test_build_graph_rejects_invalid_cost_map(bad_cost):
    with pytest.raises(ValueError):
        build_graph(bad_cost)


def test_build_graph_rejects_invalid_weights_and_grad_shapes():
    cm = np.ones((3, 3))
    with pytest.raises(ValueError):
        build_graph(cm, diagonal_weight=0.0)
    with pytest.raises(ValueError):
        build_graph(cm, direction_weight=-0.5)
    with pytest.raises(ValueError):
        build_graph(cm, grad_unit=(np.zeros((2, 2)), np.zeros((3, 3))), direction_weight=0.5)
    with pytest.raises(ValueError):
        build_graph(cm, grad_magnitude=np.zeros((2, 2)), direction_weight=0.5)


def test_direction_weight_penalizes_crossing_edge_orthogonally():
    """On a vertical edge (gradient along cols), stepping vertically (tangent)
    must stay cheaper than stepping horizontally (crossing the edge)."""
    cm = np.full((3, 3), 0.2)
    unit_gr = np.zeros((3, 3))
    unit_gc = np.ones((3, 3))  # gradient points across columns -> vertical edge
    mag = np.ones((3, 3))

    graph = build_graph(
        cm,
        connectivity=4,
        grad_unit=(unit_gr, unit_gc),
        grad_magnitude=mag,
        direction_weight=0.5,
    )
    center = pixel_to_node(1, 1, 3)
    up = pixel_to_node(0, 1, 3)  # tangent to edge
    left = pixel_to_node(1, 0, 3)  # crosses edge orthogonally

    w_tangent = graph[center, up] if graph[center, up] != 0 else graph[up, center]
    w_cross = graph[center, left] if graph[center, left] != 0 else graph[left, center]

    assert w_tangent == pytest.approx(0.2)
    assert w_cross == pytest.approx(0.7)

    # Remains symmetric under undirected Dijkstra.
    d_from_0 = scipy_dijkstra(graph, directed=False, indices=0)
    d_from_8 = scipy_dijkstra(graph, directed=False, indices=8)
    assert d_from_0[8] == pytest.approx(d_from_8[0])
