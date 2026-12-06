# Shortest-Path Imaging — Contour Segmentation via Graph Optimization

[![tests](https://github.com/RowanHoupa35/Short-Path-Imaging/actions/workflows/tests.yml/badge.svg)](https://github.com/RowanHoupa35/Short-Path-Imaging/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Context**: This project implements object contour segmentation in images by modeling the problem as a **shortest path in a pixel graph**. This approach is directly inspired by graph-based optimization segmentation methods used in medical imaging (CT, MRI, retinal imaging).

---

## Results

A closed contour traced around a lemon with five anchor points using the perceptual CIELAB color gradient (`--color`). The optimizer follows the object's full boundary (including along the occluding wedge); the naive polyline through the *same* anchors cuts straight across it (**94.7%** path cost reduction):

![Closed contour on a lemon](docs/figures/04_comparison_lemon.png)

The same idea on an axial head CT slice (`skimage.data.brain()`) — two clicks, and the path wraps around the skull rather than crossing the brain (**86.2%** path cost reduction):

![Dijkstra vs straight line on a head CT slice](docs/figures/03_comparison_ct.png)

Under the hood, the image gradient becomes a cost map where edges are cheap (dark) and flat regions are expensive (bright):

![Gradient map](docs/figures/01_gradient.png)
![Cost map with the optimal path](docs/figures/02_cost_map_path.png)

---

## Core idea

Each pixel $p = (i, j)$ of an image is modeled as a **node** in an undirected grid graph. Its local pixel cost $c(p) \in (0, 1]$ decays exponentially with the normalized local gradient magnitude $|\nabla I(p)| \in [0, 1]$ (optionally computed in perceptual CIELAB space via the Di Zenzo color gradient with `--color`):

$$c(p) = (1 - w_e) \, e^{-\alpha \, |\nabla I(p)|} + w_e \, f_Z(p)$$

where $f_Z(p) \in \{0, 1\}$ is an optional Intelligent Scissors edge-localization term (Laplacian-of-Gaussian zero-crossing or Canny edge, disabled by default with $w_e = 0$).

Two neighboring pixels $u$ and $v$ are connected by a **symmetric edge weight** averaging both endpoints and scaled by Euclidean step length $d(u, v) \in \{1, \sqrt{2}\}$:

$$w(u, v) = \left(\frac{c(u) + c(v)}{2} + \lambda_{\text{dir}} \, f_D(u, v)\right) \cdot d(u, v)$$

where $f_D(u, v) = \frac{1}{2}\bigl(|\nabla I(u)|\,|\hat{\mathbf{g}}(u)\cdot\mathbf{d}| + |\nabla I(v)|\,|\hat{\mathbf{g}}(v)\cdot\mathbf{d}|\bigr)$ optionally penalizes transitions stepping orthogonally across the local gradient unit vector $\hat{\mathbf{g}}$ ($\mathbf{d} = (v-u)/\|v-u\|$, symmetric mod $\pi$ so the graph stays undirected; disabled by default with $\lambda_{\text{dir}} = 0$).

A strong gradient signals an **edge** between two regions, so its cost is low. Dijkstra finds the minimum-cost path between pixels chosen by the user — this path naturally follows the object's contours. This mechanism follows **Live Wire / Intelligent Scissors** (Mortensen & Barrett, 1995), used in medical annotation tools such as ITK-SNAP.

---

## Project structure

```
shortest-path-imaging/
├── data/                    # Test images (fruits, head CT, synthetic)
│   └── ATTRIBUTIONS.md      # Author, source and licence links of bundled images
├── docs/figures/            # Figures displayed in this README
├── src/
│   ├── cost_map.py          # Image loading, grayscale/CIELAB gradients, LoG/Canny, cost map
│   ├── graph_builder.py     # Undirected weighted grid graph (scipy.sparse CSR)
│   ├── pathfinder.py        # Dijkstra, halved multipoint search, 4/8-conn baseline, metrics
│   ├── interactive.py       # Real-time live-wire selection (matplotlib)
│   ├── exporter.py          # Contour export (JSON/CSV/NPY) and binary mask PNG
│   ├── metrics.py           # Dice, IoU, Hausdorff, radial error + disc.png benchmark
│   └── visualizer.py        # Figures 1, 2, 3
├── tests/                   # Pytest suite (154 tests)
├── main.py                  # CLI: interactive and headless modes
├── generate_test_images.py  # (Re)generates data/ and its credits
├── pyproject.toml           # pytest, ruff and mypy configuration
├── requirements.txt
├── requirements-dev.txt     # requirements.txt + pytest, ruff, mypy, pooch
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

# Or, to also run tests, linting and type-checking (includes requirements.txt):
pip install -r requirements-dev.txt
```

Test images are already included in `data/`. To regenerate them:

```bash
python generate_test_images.py            # CT (via pooch) + synthetic + Wikimedia photos
python generate_test_images.py --offline  # skip Wikimedia downloads (CT needs pooch cache)
```

---

## Usage

### Interactive mode (live-wire)

```bash
python main.py --image data/ct/brain_axial_05.png
```

The contour **snaps to edges under the cursor in real time**. One Dijkstra run per anchor gives the entire shortest-path tree, so previewing a path to any pixel costs a pointer walk rather than a new graph search. Matplotlib pan/zoom toolbar tools can be used freely without accidentally placing anchors.

| Input | Action |
|-------|--------|
| left click | place an anchor (freezes the previewed segment) |
| mouse move | live preview from the last anchor to the cursor |
| `u` / `backspace` | undo the last action (reopens first if closed, then removes last anchor) |
| `c` | close the contour (link back to the first anchor) |
| `enter` / right click | finish |
| `escape` | clear everything |

### Non-interactive mode

Pass the endpoints and no window opens — useful for scripting, CI, exporting contours/masks, and regenerating the figures above:

```bash
# Two endpoints on a head CT slice, figures exported, no display
python main.py --image data/ct/brain_axial_05.png \
    --src 60,60 --dst 200,190 --save-figures results/ --no-show

# Closed contour on a lemon with CIELAB color gradient + JSON/mask export
python main.py --image data/fruits/lemon.jpg --sigma 2.0 --color \
    --src 163,340 --via 305,495 --via 395,440 --via 450,340 --via 305,192 --dst 163,340 \
    --export-contour results/lemon.json --export-mask results/lemon_mask.png \
    --save-figures results/ --no-show

# Intelligent Scissors features: Canny term + gradient-direction penalty
python main.py --image data/synthetic/disc.png \
    --edge-mode canny --edge-weight 0.25 --direction-weight 0.1 \
    --src 38,128 --via 128,218 --via 218,128 --via 128,38 --dst 38,128 --no-show

# Ignore weak edges (shadows, noise) below a gradient threshold
python main.py --image data/ct/brain_axial_03.png --grad-threshold 0.15
```

Coordinates are `ROW,COL` **in the original image**, and are remapped automatically when `--max-size` downscales it.

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--image PATH` | *required* | Input image (PNG, JPEG, TIFF; 8/16-bit, signed int16, grayscale, LA, RGB or RGBA) |
| `--sigma FLOAT` | `1.5` | Gaussian smoothing (`>= 0`) before the gradient |
| `--alpha FLOAT` | `8.0` | Edge sensitivity (`> 0`): `exp(-alpha * grad)` |
| `--grad-threshold FLOAT` | `0.0` | Ignore normalized gradients below this value (`[0, 1]`) |
| `--color` | off | Perceptual CIELAB color gradient (Di Zenzo) for RGB images |
| `--edge-mode {none,laplacian,canny}` | `none` | Auxiliary edge localization term (`f_Z`) |
| `--edge-weight FLOAT` | `0.0` | Blending weight (`[0, 1]`) for `--edge-mode` |
| `--direction-weight FLOAT` | `0.0` | Penalty (`>= 0`) for crossing the local gradient direction orthogonally |
| `--connectivity {4,8}` | `8` | Grid connectivity (used for both Dijkstra and naive baseline) |
| `--max-size INT` | `1536` | Downscale the largest side (`>= 0`; `0` disables it) |
| `--src ROW,COL` | — | Start pixel (skips the interactive window) |
| `--dst ROW,COL` | — | End pixel (requires `--src`) |
| `--via ROW,COL` | — | Intermediate waypoint, repeatable |
| `--export-contour PATH` | — | Export contour as `.json`, `.csv`, or `.npy` (repeatable) |
| `--export-mask PATH` | — | Export binary segmentation mask (`.png`) for a closed contour |
| `--save-figures DIR` | — | Export figures (`fig1_gradient.png`, `fig2_path.png`, `fig3_comparison.png`) |
| `--dpi INT` | `300` | Resolution (`> 0`) of the exported figures |
| `--no-compare` | off | Skip the comparison figure |
| `--no-show` | off | Never open a window (headless) |

---

## Generated visualizations

| Figure | Description |
|--------|-------------|
| **Fig 1** | Original image (grayscale or RGB) + Sobel gradient map |
| **Fig 2** | Pixel cost map $c(p)$ with the Dijkstra path, waypoints, path cost and mean cost/px |
| **Fig 3** | Dijkstra vs naive polyline, scored on the exact objective Dijkstra minimizes |

### A note on the comparison

Two numbers are reported for every path:

- **path cost** — the sum of the traversed edge weights, *i.e.* exactly the objective Dijkstra minimizes (diagonal steps and optional gradient-direction penalty included).
- **mean cost per pixel** — length-independent (without double-counting the repeated endpoint on closed contours), answering "did this path stay on edges?" without rewarding whichever path happens to be shorter.

The naive baseline is a discrete Bresenham polyline through the **same waypoints** (including the closing edge when a contour is closed interactively with `c`) and using the **same connectivity** (`4` or `8`). Comparing a 4-connected Dijkstra path against an 8-connected diagonal polyline — or a closed contour against an open baseline — would be invalid.

---

## Quantitative evaluation (`data/synthetic/disc.png`)

Run `python -m src.metrics` to evaluate four-anchor closed contour segmentation against the exact analytical disc ($r = 90$ px, centered at $(128, 128)$):

| Configuration | Dice | IoU | Hausdorff (px) | Mean radial err (px) | Max radial err (px) |
|---------------|------|-----|----------------|----------------------|---------------------|
| Sobel (default, 8-conn) | 0.9960 | 0.9920 | 1.00 | 0.24 | 0.73 |
| Sobel + LoG zero-crossing (`w=0.25`) | 0.9939 | 0.9879 | 1.00 | 0.38 | 1.00 |
| Sobel + Canny (`w=0.25`) | 0.9969 | 0.9939 | 1.00 | 0.32 | 1.00 |
| Sobel + grad direction (`λ=0.3`) | 0.9832 | 0.9670 | 2.24 | 1.23 | 2.20 |
| Sobel (4-conn) | 0.9939 | 0.9880 | 1.00 | 0.35 | 1.00 |

*(Note: on a curved discrete boundary, a large `direction_weight` penalizes staircasing between orthogonal and diagonal steps; moderate values around `0.05–0.15` work best on smooth circles while higher values help prevent jumping orthogonally onto nearby parallel edges.)*

---

## Algorithmic pipeline

```
Image (PNG/JPEG/TIFF)
    │
    ▼ load_image()                 → float64 [0, 1] (grayscale or RGB, alpha over white)
    │
    ▼ downscale_to_max_size()      → bounded pixel count (--max-size)
    │
    ▼ compute_gradient_components()→ single pass: Sobel magnitude (gray or CIELAB) + unit direction
    │
    ▼ cost_map_from_gradient()     → c(p) = (1 - w_e) exp(-α |∇I|) + w_e f_Z
    │
    ▼ build_graph()                → undirected sparse CSR matrix (int32 indices, 4- or 8-conn)
    │
    ▼ dijkstra_from()              → 1 tree per anchor (live-wire) or ceil(k / 2) trees (multipoint)
    │
    ▼ path_from_predecessors()     → plain Python (int, int) pixels, reused per mouse move
    │
    ▼ exporter / visualizer        → JSON/CSV/NPY + binary mask PNG + up to 3 figures (when needed)
```

---

## Performance and memory

The graph holds **one node per pixel** and stores each undirected edge once with `int32` indices (switching to `int64` when `max(N, total_edges) > 2^31 - 1`), so memory grows linearly with pixel count. Because the graph is undirected, `find_path_multipoint` roots Dijkstra at every second waypoint (`waypoints[1::2]`), cutting the number of searches from $k$ to $\lceil k / 2 \rceil$ while keeping only one tree in memory at a time.

Measured on an Apple Silicon laptop, 8-connectivity:

| Image size | Pixels | Edges | Graph build | Dijkstra |
|-----------|--------|-------|-------------|----------|
| 256 × 256 | 0.1 Mpx | 0.3 M | 0.00 s | 0.01 s |
| 512 × 512 | 0.3 Mpx | 1.0 M | 0.01 s | 0.05 s |
| 1024 × 1024 | 1.0 Mpx | 4.2 M | 0.04 s | 0.24 s |
| 1536 × 1536 | 2.4 Mpx | 9.4 M | 0.08 s | 0.67 s |
| 2048 × 2048 | 4.2 Mpx | 16.8 M | 0.24 s | 1.35 s |

With preallocated slice-based COO construction and `int32` indices, a full-resolution 8 Mpx photograph builds a 32 M-edge graph and peaks around **1.6 GB of RAM** (down from 2.9 GB prior to optimization). `--max-size` defaults to 1536 px for snappy interactive use; pass `--max-size 0` to work at native resolution.

---

## Tests & quality checks

154 tests covering the cost map (grayscale, CIELAB, LoG, Canny, alpha compositing, int16), graph builder, pathfinder (halved multipoint Dijkstra, 4/8-conn baseline, direction weights, cycle guard), live-wire interaction (`close → undo`, toolbar guard, button filter, `keymap.back`), visualizer, exporters, quantitative disc metrics, and CLI end to end:

```bash
pip install -r requirements-dev.txt
pytest                   # configuration in pyproject.toml
ruff check .             # lint
ruff format --check .    # formatting
mypy                     # static type checking
```

---

## Connection to graph-based medical segmentation

This implementation is a practical introduction to graph-based segmentation methods (Graph Cuts, Random Walker, Shortest Path) widely used in medical imaging:

- **Intelligent Scissors** (Mortensen & Barrett, 1995) — interactive segmentation used in many annotation tools.
- **Graph Cuts** (Boykov & Jolly, 2001) — organ segmentation via min-cut / max-flow.
- **Random Walker** (Grady, 2006) — probabilistic segmentation via the graph Laplace equation.

### Going further

The bundled head CT slices come from `skimage.data.brain()` (UNC Volume Rendering Test Data Set). To try the method on clinical research datasets, see [BraTS](https://www.med.upenn.edu/cbica/brats/) (brain tumour MRI) or [DRIVE](https://drive.grand-challenge.org/) (retinal vessel segmentation) — both require registration and are **not** redistributed here.

---

## Image credits

Every image in `data/` is documented in [data/ATTRIBUTIONS.md](data/ATTRIBUTIONS.md) with its author, source and licence link. The Wikimedia Commons photographs are **CC BY 2.0** or **CC BY-SA 3.0**; both **require attribution** and an indication of changes made (downscaling to 1024 px), so keep that file alongside the images if you redistribute them.

---

## License

The source code is distributed under the MIT License — see [LICENSE](LICENSE).
The bundled images keep their own licences (see above).
