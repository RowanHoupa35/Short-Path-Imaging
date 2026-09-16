# Shortest-Path Imaging — Contour Segmentation via Graph Optimization

[![tests](https://github.com/RowanHoupa35/Short-Path-Imaging/actions/workflows/tests.yml/badge.svg)](https://github.com/RowanHoupa35/Short-Path-Imaging/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Context**: This project implements object contour segmentation in images by modeling the problem as a **shortest path in a pixel graph**. This approach is directly inspired by graph-based optimization segmentation methods used in medical imaging (MRI, retinal imaging).

---

## Results

A contour traced around a lemon with four anchor points. The optimizer follows
the object's edge; the naive polyline through the *same* anchors cuts straight
across it.

![Closed contour on a lemon](docs/figures/04_comparison_lemon.png)

The same idea on an axial brain MRI slice — two clicks, and the path wraps
around the skull rather than crossing the brain:

![Dijkstra vs straight line on an MRI slice](docs/figures/03_comparison_mri.png)

Under the hood, the image gradient becomes a cost map where edges are cheap
(dark) and flat regions are expensive (bright):

![Gradient map](docs/figures/01_gradient.png)
![Cost map with the optimal path](docs/figures/02_cost_map_path.png)

---

## Core idea

Each pixel $(i, j)$ of an image is modeled as a **node** in a grid graph. Two neighboring pixels are connected by an edge whose **weight decays exponentially with the local gradient**:

$$w(u, v) = e^{-\alpha \, |\nabla I|}$$

A strong gradient signals an **edge** between two regions, so its cost is low. Dijkstra finds the minimum-cost path between two pixels chosen by the user — this path naturally follows the object's contours.

This mechanism is a special case of **Live Wire / Intelligent Scissors** methods, used in medical annotation software such as ITK-SNAP.

---

## Project structure

```
shortest-path-imaging/
├── data/                    # Test images (fruits, MRI, synthetic)
│   └── ATTRIBUTIONS.md      # Author and licence of every bundled image
├── docs/figures/            # Figures used in this README
├── src/
│   ├── cost_map.py          # Image loading + gradient map + cost map + downscaling
│   ├── graph_builder.py     # Weighted grid graph (scipy.sparse CSR)
│   ├── pathfinder.py        # Dijkstra, search-tree reuse, path metrics
│   ├── interactive.py       # Real-time live-wire selection (matplotlib)
│   └── visualizer.py        # Figures 1, 2, 3
├── tests/                   # Pytest suite (92 tests)
├── main.py                  # CLI: interactive and headless modes
├── generate_test_images.py  # (Re)generates data/ and its credits
├── pyproject.toml           # pytest + ruff configuration
├── requirements.txt
├── requirements-dev.txt     # requirements.txt + pytest, ruff, pooch
├── LICENSE
└── README.md
```

---

## Installation

Requirements: Python ≥ 3.10.

```bash
git clone https://github.com/RowanHoupa35/Short-Path-Imaging.git
cd Short-Path-Imaging

# Virtual environment (venv or conda), then:
pip install -r requirements.txt

# To run the tests, also install the dev dependencies:
pip install -r requirements-dev.txt
```

Test images are already included in `data/`. To regenerate them:

```bash
python generate_test_images.py            # MRI + synthetic + Wikimedia photos
python generate_test_images.py --offline  # skip the downloads
```

---

## Usage

### Interactive mode (live-wire)

```bash
python main.py --image data/mri/brain_axial_05.png
```

The contour **snaps to edges under the cursor in real time**. One Dijkstra run
per anchor gives the entire shortest-path tree, so previewing a path to any
pixel costs a pointer walk rather than a new graph search.

| Input | Action |
|-------|--------|
| left click | place an anchor (freezes the previewed segment) |
| mouse move | live preview from the last anchor to the cursor |
| `u` / `backspace` | undo the last anchor |
| `c` | close the contour (link back to the first anchor) |
| `enter` / right click | finish |
| `escape` | clear everything |

### Non-interactive mode

Pass the endpoints and no window opens — useful for scripting, CI and
regenerating the figures above:

```bash
# Two endpoints, figures exported, no display
python main.py --image data/mri/brain_axial_05.png \
    --src 60,60 --dst 200,190 --save-figures results/ --no-show

# Closed contour through four anchors
python main.py --image data/fruits/lemon.jpg --sigma 2.0 \
    --src 155,340 --via 305,500 --via 460,340 --via 305,180 --dst 155,340 \
    --save-figures results/ --no-show

# Ignore weak edges (shadows, noise) below a gradient threshold
python main.py --image data/mri/brain_axial_03.png --grad-threshold 0.15
```

Coordinates are `ROW,COL` **in the original image**, and are remapped
automatically when `--max-size` downscales it.

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--image PATH` | *required* | Input image (PNG, JPEG, TIFF; 8/16-bit, grayscale, RGB or RGBA) |
| `--sigma FLOAT` | `1.5` | Gaussian smoothing before the gradient |
| `--alpha FLOAT` | `8.0` | Edge sensitivity: `cost = exp(-alpha * grad)` |
| `--grad-threshold FLOAT` | `0.0` | Ignore normalized gradients below this value |
| `--connectivity {4,8}` | `8` | Grid connectivity |
| `--max-size INT` | `1536` | Downscale the largest side; `0` disables it |
| `--src ROW,COL` | — | Start pixel (skips the interactive window) |
| `--dst ROW,COL` | — | End pixel (requires `--src`) |
| `--via ROW,COL` | — | Intermediate waypoint, repeatable |
| `--save-figures DIR` | — | Export the figures to this directory |
| `--dpi INT` | `300` | Resolution of the exported figures |
| `--no-compare` | off | Skip the comparison figure |
| `--no-show` | off | Never open a window (headless) |

---

## Generated visualizations

| Figure | Description |
|--------|-------------|
| **Fig 1** | Original image + Sobel gradient map |
| **Fig 2** | Cost map $w = e^{-\alpha \|\nabla I\|}$ with the Dijkstra path overlaid |
| **Fig 3** | Dijkstra vs naive polyline, scored on the metric Dijkstra minimizes |

### A note on the comparison

Two numbers are reported for every path:

- **path cost** — the sum of the traversed edge weights, *i.e.* exactly the
  objective Dijkstra minimizes (diagonal steps included).
- **mean cost per pixel** — length-independent, so it answers "did this path
  stay on edges?" without rewarding whichever path happens to be shorter.

The naive baseline is a Bresenham polyline through the **same waypoints**.
Comparing a multi-waypoint contour against a single straight segment would
penalize the optimizer for detours the user explicitly asked for.

---

## Algorithmic pipeline

```
Image (PNG/JPEG/TIFF)
    │
    ▼ load_image()            → grayscale [0, 1]
    │
    ▼ downscale_to_max_size() → bounded pixel count (--max-size)
    │
    ▼ compute_gradient_map()  → Sobel after Gaussian smoothing (σ)
    │
    ▼ compute_cost_map()      → w = exp(-α · |∇I|)
    │
    ▼ build_graph()           → sparse CSR matrix (4- or 8-connectivity)
    │
    ▼ dijkstra_from()         → full shortest-path tree from one anchor
    │
    ▼ path_from_predecessors()→ list of pixels (row, col), reused per mouse move
    │
    ▼ visualizer              → 3 high-resolution figures
```

---

## Performance and memory

The graph holds **one node per pixel**, so memory grows linearly with the pixel
count. Measured on an Apple Silicon laptop, 8-connectivity:

| Image size | Pixels | Edges | Graph build | Dijkstra |
|-----------|--------|-------|-------------|----------|
| 256 × 256 | 0.1 Mpx | 0.3 M | 0.00 s | 0.01 s |
| 512 × 512 | 0.3 Mpx | 1.0 M | 0.01 s | 0.05 s |
| 1024 × 1024 | 1.0 Mpx | 4.2 M | 0.04 s | 0.24 s |
| 1536 × 1536 | 2.4 Mpx | 9.4 M | 0.08 s | 0.67 s |
| 2048 × 2048 | 4.2 Mpx | 16.8 M | 0.24 s | 1.35 s |

A full-resolution 8 Mpx photograph builds a 32 M-edge graph and peaks near
3 GB of RAM, which is why `--max-size` defaults to 1536 px. Pass `--max-size 0`
to work at native resolution.

---

## Tests

92 tests covering the cost map, the graph builder, the pathfinder, the
live-wire interaction (driven by synthetic matplotlib events) and the CLI
end to end:

```bash
pip install -r requirements-dev.txt
pytest          # configuration lives in pyproject.toml
ruff check .    # lint
```

---

## Connection to graph-based medical segmentation

This implementation is a practical introduction to graph-based segmentation methods (Graph Cuts, Random Walker, Shortest Path) widely used in medical imaging:

- **Intelligent Scissors** (Mortensen & Barrett, 1995) — interactive segmentation used in many annotation tools.
- **Graph Cuts** (Boykov & Jolly, 2001) — organ segmentation via min-cut / max-flow.
- **Random Walker** (Grady, 2006) — probabilistic segmentation via the graph Laplace equation.

The conceptual bridge is direct: minimizing a cost over a pixel graph amounts to solving a discrete optimization problem on a grid structure — the foundation of graph-based medical segmentation approaches.

### Going further

The bundled MRI slices come from `skimage.data.brain()`. To try the method on
real research datasets, see [BraTS](https://www.med.upenn.edu/cbica/brats/)
(brain tumour MRI) or [DRIVE](https://drive.grand-challenge.org/) (retinal
vessel segmentation) — both require registration and are **not** redistributed
here.

---

## Image credits

Every image in `data/` is documented in [data/ATTRIBUTIONS.md](data/ATTRIBUTIONS.md)
with its author, source and licence. The Wikimedia Commons photographs are
CC0, CC BY 2.0 or CC BY-SA 3.0; the latter two **require attribution**, so keep
that file alongside the images if you redistribute them.

---

## License

The source code is distributed under the MIT License — see [LICENSE](LICENSE).
The bundled images keep their own licences (see above).
