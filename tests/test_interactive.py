"""Tests of the live-wire selector, driven by synthetic matplotlib events."""

import matplotlib

matplotlib.use("Agg")  # no display in CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import src.interactive as interactive  # noqa: E402
from src.graph_builder import build_graph  # noqa: E402
from src.interactive import LiveWireSelector  # noqa: E402

H, W = 12, 12


class FakeEvent:
    """Minimal stand-in for matplotlib's MouseEvent / KeyEvent."""

    def __init__(self, ax=None, xdata=None, ydata=None, button=1, key=None):
        self.inaxes = ax
        self.xdata = xdata
        self.ydata = ydata
        self.button = button
        self.key = key


@pytest.fixture
def selector():
    rng = np.random.default_rng(0)
    cost_map = rng.uniform(0.1, 1.0, size=(H, W))
    graph = build_graph(cost_map, connectivity=8)

    fig, ax = plt.subplots()
    ax.imshow(cost_map, cmap="gray")
    sel = LiveWireSelector(ax, graph, (H, W))
    yield sel
    sel.disconnect()
    plt.close(fig)


def click(sel, row, col, button=1):
    sel._on_click(FakeEvent(ax=sel.ax, xdata=float(col), ydata=float(row), button=button))


def move(sel, row, col):
    sel._on_move(FakeEvent(ax=sel.ax, xdata=float(col), ydata=float(row)))


def press(sel, key):
    sel._on_key(FakeEvent(key=key))


# ---------------------------------------------------------------------------
# Anchors and contour
# ---------------------------------------------------------------------------


def test_first_click_places_an_anchor_without_a_segment(selector):
    click(selector, 2, 2)

    assert selector.anchors == [(2, 2)]
    assert selector.segments == []
    assert selector.path == [(2, 2)]


def test_second_click_freezes_a_segment(selector):
    click(selector, 0, 0)
    click(selector, 5, 5)

    assert selector.anchors == [(0, 0), (5, 5)]
    assert selector.path[0] == (0, 0)
    assert selector.path[-1] == (5, 5)


def test_junction_pixels_are_not_duplicated(selector):
    click(selector, 0, 0)
    click(selector, 0, 5)
    click(selector, 0, 11)

    assert selector.path.count((0, 5)) == 1


def test_click_outside_the_axes_is_ignored(selector):
    selector._on_click(FakeEvent(ax=None, xdata=1.0, ydata=1.0))

    assert selector.anchors == []


def test_click_on_the_border_is_clipped_in_bounds(selector):
    # imshow spans -0.5 .. W-0.5; rounding alone would yield column W.
    click(selector, H - 0.5, W - 0.5)

    row, col = selector.anchors[0]
    assert 0 <= row < H and 0 <= col < W


def test_negative_border_click_is_clipped(selector):
    click(selector, -0.5, -0.5)

    assert selector.anchors == [(0, 0)]


# ---------------------------------------------------------------------------
# Live preview
# ---------------------------------------------------------------------------


def test_mouse_move_previews_a_path_after_an_anchor(selector):
    click(selector, 0, 0)
    move(selector, 6, 6)

    xs, ys = selector._preview_line.get_data()
    assert len(xs) > 1
    assert (ys[0], xs[0]) == (0, 0)  # preview starts at the anchor
    assert (ys[-1], xs[-1]) == (6, 6)  # and ends under the cursor


def test_mouse_move_without_anchor_does_nothing(selector):
    move(selector, 5, 5)

    xs, _ = selector._preview_line.get_data()
    assert len(xs) == 0


def test_preview_is_cleared_once_finished(selector):
    click(selector, 0, 0)
    move(selector, 6, 6)
    press(selector, "enter")

    xs, _ = selector._preview_line.get_data()
    assert len(xs) == 0
    assert selector.finished


def test_one_dijkstra_run_per_anchor_not_per_mouse_move(selector, monkeypatch):
    """The whole point of the live-wire: the search tree is computed once per
    anchor and reused for every mouse move."""
    calls = {"n": 0}
    original = interactive.dijkstra_from

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(interactive, "dijkstra_from", counting)

    click(selector, 0, 0)
    for i in range(50):
        move(selector, i % H, (i * 3) % W)

    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# Keyboard actions
# ---------------------------------------------------------------------------


def test_undo_removes_the_last_anchor(selector):
    click(selector, 0, 0)
    click(selector, 5, 5)
    press(selector, "u")

    assert selector.anchors == [(0, 0)]
    assert selector.segments == []


def test_undo_on_empty_selection_is_harmless(selector):
    press(selector, "u")

    assert selector.anchors == []


def test_close_contour_links_back_to_the_first_anchor(selector):
    click(selector, 1, 1)
    click(selector, 1, 9)
    click(selector, 9, 9)
    press(selector, "c")

    assert selector.closed
    assert selector.finished
    assert selector.path[0] == (1, 1)
    assert selector.path[-1] == (1, 1)  # back to the start


def test_close_contour_needs_at_least_three_anchors(selector):
    click(selector, 1, 1)
    click(selector, 5, 5)
    press(selector, "c")

    assert not selector.closed


def test_escape_clears_everything(selector):
    click(selector, 1, 1)
    click(selector, 5, 5)
    press(selector, "escape")

    assert selector.anchors == []
    assert selector.segments == []
    assert selector.path == []


def test_right_click_finishes(selector):
    click(selector, 1, 1)
    click(selector, 4, 4)
    click(selector, 0, 0, button=3)

    assert selector.finished
    assert len(selector.anchors) == 2  # the right click is not an anchor


def test_clicks_after_finishing_are_ignored(selector):
    click(selector, 1, 1)
    press(selector, "enter")
    click(selector, 5, 5)

    assert selector.anchors == [(1, 1)]


def test_undo_after_close_reopens_without_desync_or_jumps(selector, monkeypatch):
    """Regression: pressing `u` after `c` must reopen cleanly keeping all anchors
    and without breaking segment continuity on subsequent clicks."""
    click(selector, 1, 1)
    click(selector, 1, 9)
    click(selector, 9, 9)
    press(selector, "c")

    assert selector.closed
    assert selector.waypoints == [(1, 1), (1, 9), (9, 9), (1, 1)]
    assert len(selector.segments) == 3

    calls = {"n": 0}
    orig = interactive.dijkstra_from

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(interactive, "dijkstra_from", counting)

    # First undo reopens the contour and reuses the existing tree rooted at (9, 9).
    press(selector, "u")
    assert not selector.closed
    assert not selector.finished
    assert selector.anchors == [(1, 1), (1, 9), (9, 9)]
    assert selector.waypoints == [(1, 1), (1, 9), (9, 9)]
    assert len(selector.segments) == 2
    assert selector.segments[-1][-1] == (9, 9)
    assert calls["n"] == 0

    # Adding another anchor afterwards produces a fully connected path.
    click(selector, 9, 2)
    path = selector.path
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        assert max(abs(r1 - r0), abs(c1 - c0)) == 1

    # Another undo pops (9, 2) cleanly.
    press(selector, "u")
    assert selector.anchors == [(1, 1), (1, 9), (9, 9)]
    assert len(selector.segments) == 2


def test_middle_click_is_ignored(selector):
    click(selector, 3, 3, button=2)
    assert selector.anchors == []


def test_click_ignored_when_toolbar_zoom_or_pan_is_active(selector):
    from contextlib import nullcontext

    class FakeToolbar:
        mode = "zoom rect"

        def _wait_cursor_for_draw_cm(self):
            return nullcontext()

    selector.ax.figure.canvas.toolbar = FakeToolbar()
    click(selector, 4, 4, button=1)
    assert selector.anchors == []

    selector.ax.figure.canvas.toolbar.mode = ""
    click(selector, 4, 4, button=1)
    assert selector.anchors == [(4, 4)]


def test_close_key_ignored_after_finish(selector):
    click(selector, 1, 1)
    click(selector, 1, 9)
    click(selector, 9, 9)
    press(selector, "enter")
    press(selector, "c")

    assert selector.finished
    assert not selector.closed


def test_keymap_back_is_disabled_during_selection_and_restored():
    orig_back = list(matplotlib.rcParams["keymap.back"])
    matplotlib.rcParams["keymap.back"] = ["left", "c", "backspace"]
    try:
        graph = build_graph(np.ones((6, 6)), connectivity=8)
        fig, ax = plt.subplots()
        sel = LiveWireSelector(ax, graph, (6, 6))
        assert "c" not in matplotlib.rcParams["keymap.back"]
        assert "backspace" not in matplotlib.rcParams["keymap.back"]
        sel.disconnect()
        assert matplotlib.rcParams["keymap.back"] == ["left", "c", "backspace"]
        plt.close(fig)
    finally:
        matplotlib.rcParams["keymap.back"] = orig_back
