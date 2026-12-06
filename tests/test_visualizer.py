"""Unit tests for src/visualizer.py."""

import matplotlib

matplotlib.use("Agg")  # no display in CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import src.visualizer as visualizer  # noqa: E402
from src.visualizer import (  # noqa: E402
    figure_comparison,
    figure_cost_and_path,
    figure_image_and_gradient,
)


def _sample_data():
    gray = np.linspace(0.0, 1.0, 20 * 30).reshape(20, 30)
    grad = np.full((20, 30), 0.3)
    cost = np.full((20, 30), 0.5)
    open_path = [(2, 2), (2, 3), (3, 4), (4, 5)]
    closed_path = [(2, 2), (2, 3), (3, 3), (3, 2), (2, 2)]
    return gray, grad, cost, open_path, closed_path


def test_dead_code_overlay_helper_was_removed():
    assert not hasattr(visualizer, "overlay_path_on_image")


def test_figure_image_and_gradient_grayscale_and_rgb(tmp_path):
    gray, grad, _, _, _ = _sample_data()
    out_gray = tmp_path / "f1_gray.png"
    fig1 = figure_image_and_gradient(gray, grad, save_path=str(out_gray), dpi=40)
    assert out_gray.is_file()
    assert fig1.axes[0].get_title() == "Grayscale image"
    plt.close(fig1)

    rgb = np.stack([gray, gray, gray], axis=-1)
    fig2 = figure_image_and_gradient(rgb, grad)
    assert fig2.axes[0].get_title() == "Input image"
    plt.close(fig2)


def test_figure_cost_and_path_open_vs_closed_labels(tmp_path):
    _, _, cost, open_path, closed_path = _sample_data()

    fig_open = figure_cost_and_path(
        cost,
        open_path,
        src_pixel=(2, 2),
        dst_pixel=(4, 5),
        waypoints=[(2, 3)],
        save_path=str(tmp_path / "open.png"),
        dpi=40,
    )
    labels_open = {t.get_text() for t in fig_open.axes[0].texts}
    assert {"S", "D", "W1"} <= labels_open
    assert "path cost:" in fig_open.axes[0].get_title()
    # Offsets must be in display points, not data pixels.
    assert all(t.anncoords == "offset points" for t in fig_open.axes[0].texts)
    assert (tmp_path / "open.png").is_file()
    plt.close(fig_open)

    fig_closed = figure_cost_and_path(
        cost,
        closed_path,
        src_pixel=(2, 2),
        dst_pixel=(2, 2),
        waypoints=[(2, 3), (3, 3)],
    )
    labels_closed = {t.get_text() for t in fig_closed.axes[0].texts}
    assert "S/D" in labels_closed
    assert "S" not in labels_closed
    assert "D" not in labels_closed
    assert {"W1", "W2"} <= labels_closed
    plt.close(fig_closed)


def test_figure_comparison_shows_waypoints_and_merges_closed_endpoints(tmp_path):
    gray, _, cost, _, closed_path = _sample_data()
    out = tmp_path / "cmp.png"
    fig = figure_comparison(
        gray,
        cost,
        closed_path,
        closed_path,
        src_pixel=(2, 2),
        dst_pixel=(2, 2),
        waypoints=[(2, 3), (3, 3)],
        save_path=str(out),
        dpi=40,
        edge_cost_dijkstra=1.5,
        edge_cost_naive=3.0,
    )
    assert out.is_file()
    for ax in fig.axes[:2]:
        labels = {t.get_text() for t in ax.texts}
        assert {"S/D", "W1", "W2"} <= labels
    footer = " ".join(t.get_text() for t in fig.texts)
    assert "50.0%" in footer
    plt.close(fig)


def test_figure_comparison_handles_higher_dijkstra_cost_caption():
    gray, _, cost, open_path, _ = _sample_data()
    fig = figure_comparison(
        gray,
        cost,
        open_path,
        open_path,
        src_pixel=(2, 2),
        dst_pixel=(4, 5),
        edge_cost_dijkstra=12.0,
        edge_cost_naive=10.0,
    )
    footer = " ".join(t.get_text() for t in fig.texts)
    assert "20.0% higher" in footer
    plt.close(fig)
