"""
interactive.py — Real-time live-wire selection on a matplotlib axes.

This is the interaction model of Intelligent Scissors (Mortensen & Barrett,
1995): the contour snaps to edges under the cursor as the mouse moves, and
clicks only pin down the parts the user is happy with.

It is cheap because `dijkstra_from` returns the entire shortest-path tree for
one anchor. Every mouse move then costs a pointer walk over the predecessor
array — no graph search. One Dijkstra per anchor, not per mouse move.

Controls
--------
    left click     place an anchor (freezes the previewed segment)
    mouse move     live preview from the last anchor to the cursor
    u / backspace  undo the last action (reopens first if closed, then pops anchor)
    c              close the contour (link the last anchor back to the first)
    enter / right click / window close
                   finish
    escape         clear everything
"""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from scipy.sparse import csr_matrix

from src.pathfinder import dijkstra_from, path_from_predecessors

_HELP = "left click: anchor  |  move: live preview  |  u: undo  |  c: close contour  |  enter: done"
_CONFLICTING_BACK_KEYS = ("c", "backspace")


class LiveWireSelector:
    """
    Collects an edge-following contour interactively.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes displaying the image.
    graph : scipy.sparse.csr_matrix
        Pixel graph (output of graph_builder.build_graph).
    image_shape : (H, W)
    """

    def __init__(self, ax: Axes, graph: csr_matrix, image_shape: tuple[int, int]) -> None:
        self.ax = ax
        self.graph = graph
        self.image_shape = image_shape

        self.anchors: list[tuple[int, int]] = []
        self.segments: list[list[tuple[int, int]]] = []  # one frozen path per hop
        self.closed = False
        self.finished = False

        self._predecessors: np.ndarray | None = None  # tree rooted at the last anchor
        self._last_hover: tuple[int, int] | None = None

        # Prevent matplotlib's default `keymap.back` (`c`, `backspace`) from
        # stepping the zoom history while the user closes or undoes a contour.
        self._saved_keymap_back: list[str] | None = None
        if "keymap.back" in matplotlib.rcParams:
            current_back = list(matplotlib.rcParams["keymap.back"])
            self._saved_keymap_back = current_back
            matplotlib.rcParams["keymap.back"] = [
                k for k in current_back if k not in _CONFLICTING_BACK_KEYS
            ]

        (self._confirmed_line,) = ax.plot(
            [], [], color="#FF3B30", linewidth=1.8, zorder=4, label="Contour"
        )
        (self._preview_line,) = ax.plot(
            [], [], color="#00E5FF", linewidth=1.4, linestyle="-", zorder=5
        )
        (self._anchor_markers,) = ax.plot([], [], "o", color="#FFD700", markersize=6, zorder=6)

        self._cids = [
            ax.figure.canvas.mpl_connect("button_press_event", self._on_click),
            ax.figure.canvas.mpl_connect("motion_notify_event", self._on_move),
            ax.figure.canvas.mpl_connect("key_press_event", self._on_key),
        ]
        self._set_title(_HELP)

    # -- public API ---------------------------------------------------------

    @property
    def waypoints(self) -> list[tuple[int, int]]:
        """
        Ordered waypoints corresponding to `path`.

        Matches `anchors` for open contours, and appends `anchors[0]` when the
        contour was closed with `c` so downstream comparisons evaluate a closed
        baseline against the closed Dijkstra contour.
        """
        if self.closed and self.anchors:
            return [*self.anchors, self.anchors[0]]
        return list(self.anchors)

    @property
    def path(self) -> list[tuple[int, int]]:
        """The confirmed contour, junction pixels included only once."""
        full: list[tuple[int, int]] = []
        for i, segment in enumerate(self.segments):
            full.extend(segment if i == 0 else segment[1:])
        if not full and self.anchors:
            return [self.anchors[0]]
        return full

    def disconnect(self) -> None:
        for cid in self._cids:
            self.ax.figure.canvas.mpl_disconnect(cid)
        self._cids = []
        if self._saved_keymap_back is not None and "keymap.back" in matplotlib.rcParams:
            matplotlib.rcParams["keymap.back"] = self._saved_keymap_back
            self._saved_keymap_back = None

    # -- event handlers -----------------------------------------------------

    def _on_click(self, event: Any) -> None:
        if self.finished:
            return
        # Ignore clicks while the matplotlib pan/zoom toolbar tool is active.
        toolbar: Any = getattr(self.ax.figure.canvas, "toolbar", None)
        if toolbar is not None and bool(getattr(toolbar, "mode", None)):
            return
        if event.button == 3:  # right click finishes
            self._finish()
            return
        if event.button != 1:  # ignore middle click, scroll, and extra mouse buttons
            return

        pixel = self._event_pixel(event)
        if pixel is None:
            return

        if self.anchors:
            segment = self._path_to(pixel)
            if segment is None:
                print(f"  No path to pixel {pixel} — click ignored.")
                return
            self.segments.append(segment)

        self.anchors.append(pixel)
        self._last_hover = None
        print(f"  Anchor {len(self.anchors)}: pixel {pixel}")
        self._recompute_tree()
        self._preview_line.set_data([], [])
        self._redraw()

    def _on_move(self, event: Any) -> None:
        if self.finished or self._predecessors is None:
            return

        pixel = self._event_pixel(event)
        if pixel is None or pixel == self._last_hover:
            return
        self._last_hover = pixel

        segment = self._path_to(pixel)
        if segment is None:
            self._preview_line.set_data([], [])
        else:
            rows, cols = zip(*segment, strict=True)
            self._preview_line.set_data(cols, rows)
        self.ax.figure.canvas.draw_idle()

    def _on_key(self, event: Any) -> None:
        if event.key in ("enter", "return"):
            self._finish()
        elif event.key in ("u", "backspace"):
            self._undo()
        elif event.key == "c" and not self.finished:
            self._close_contour()
        elif event.key == "escape":
            self._clear()

    # -- actions ------------------------------------------------------------

    def _finish(self) -> None:
        self.finished = True
        self._preview_line.set_data([], [])
        status = "closed" if self.closed else "open"
        self._set_title(f"Done — {len(self.anchors)} anchors ({status}). Close the window.")
        self._redraw()

    def _undo(self) -> None:
        if not self.anchors:
            return
        self._last_hover = None
        if self.closed:
            # First undo after closing only removes the closing segment so the
            # invariant len(segments) == len(anchors) - 1 stays intact, and the
            # tree rooted at anchors[-1] can be reused without recomputing.
            if self.segments:
                self.segments.pop()
            self.closed = False
            self.finished = False
            if self._predecessors is None:
                self._recompute_tree()
            else:
                self._set_title(_HELP)
            self._preview_line.set_data([], [])
            print(f"  Undo — contour reopened ({len(self.anchors)} anchors).")
            self._redraw()
            return

        self.anchors.pop()
        if self.segments:
            self.segments.pop()
        self.finished = False
        self._recompute_tree()
        self._preview_line.set_data([], [])
        print(f"  Undo — {len(self.anchors)} anchor(s) left.")
        self._redraw()

    def _close_contour(self) -> None:
        if self.finished or len(self.anchors) < 3 or self.closed:
            return
        segment = self._path_to(self.anchors[0])
        if segment is None:
            print("  Cannot close the contour: no path back to the first anchor.")
            return
        self.segments.append(segment)
        self.closed = True
        print("  Contour closed.")
        self._finish()

    def _clear(self) -> None:
        self.anchors.clear()
        self.segments.clear()
        self.closed = False
        self.finished = False
        self._predecessors = None
        self._last_hover = None
        self._preview_line.set_data([], [])
        self._set_title(_HELP)
        self._redraw()

    # -- internals ----------------------------------------------------------

    def _event_pixel(self, event: Any) -> tuple[int, int] | None:
        """Maps a mouse event to a valid in-bounds pixel, or None."""
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return None
        H, W = self.image_shape
        # imshow spans -0.5 .. W-0.5, so rounding alone can land on W: clip it,
        # otherwise column W silently wraps onto the next row.
        col = int(np.clip(round(event.xdata), 0, W - 1))
        row = int(np.clip(round(event.ydata), 0, H - 1))
        return row, col

    def _recompute_tree(self) -> None:
        """One Dijkstra run per anchor; every mouse move reuses this tree."""
        if not self.anchors:
            self._predecessors = None
            return
        self._set_title("Computing the shortest-path tree...")
        canvas = self.ax.figure.canvas
        canvas.draw()
        canvas.flush_events()
        _, self._predecessors = dijkstra_from(self.graph, self.anchors[-1], self.image_shape)
        self._set_title(_HELP)

    def _path_to(self, pixel: tuple[int, int]) -> list[tuple[int, int]] | None:
        if self._predecessors is None:
            return None
        try:
            return path_from_predecessors(
                self._predecessors, self.anchors[-1], pixel, self.image_shape
            )
        except ValueError:
            return None  # unreachable pixel

    def _set_title(self, text: str) -> None:
        self.ax.set_title(text, fontsize=9)

    def _redraw(self) -> None:
        path = self.path
        if path:
            rows, cols = zip(*path, strict=True)
            self._confirmed_line.set_data(cols, rows)
        else:
            self._confirmed_line.set_data([], [])

        if self.anchors:
            rows, cols = zip(*self.anchors, strict=True)
            self._anchor_markers.set_data(cols, rows)
        else:
            self._anchor_markers.set_data([], [])

        self.ax.figure.canvas.draw_idle()
