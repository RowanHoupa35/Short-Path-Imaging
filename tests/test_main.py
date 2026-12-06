"""End-to-end tests of the CLI and the non-interactive pipeline."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # no display in CI

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import main as main_module  # noqa: E402
from main import _parse_args, parse_pixel, rescale_pixel, run  # noqa: E402

IMAGE = "data/ct/brain_axial_05.png"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def test_parse_pixel_valid():
    assert parse_pixel("12,34") == (12, 34)
    assert parse_pixel(" 12 , 34 ") == (12, 34)


@pytest.mark.parametrize("text", ["12", "12,34,56", "a,b", "12.5,3", "-1,2"])
def test_parse_pixel_invalid(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_pixel(text)


def test_image_argument_is_required():
    with pytest.raises(SystemExit):
        _parse_args([])


def test_src_without_dst_is_rejected():
    with pytest.raises(SystemExit):
        _parse_args(["--image", IMAGE, "--src", "1,1"])


def test_via_without_src_is_rejected():
    with pytest.raises(SystemExit):
        _parse_args(["--image", IMAGE, "--via", "1,1"])


def test_no_show_requires_endpoints():
    with pytest.raises(SystemExit):
        _parse_args(["--image", IMAGE, "--no-show"])


def test_max_size_defaults_to_a_sane_value():
    args = _parse_args(["--image", IMAGE])
    assert args.max_size > 0


# ---------------------------------------------------------------------------
# Coordinate rescaling
# ---------------------------------------------------------------------------


def test_rescale_pixel_maps_original_coordinates():
    assert rescale_pixel((100, 200), 0.5, (100, 200)) == (50, 100)


def test_rescale_pixel_clips_to_bounds():
    # Rounding on the border must not wrap onto the next row.
    assert rescale_pixel((999, 999), 1.0, (10, 10)) == (9, 9)


def test_rescale_pixel_identity_when_not_downscaled():
    assert rescale_pixel((7, 3), 1.0, (20, 20)) == (7, 3)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def test_run_headless_produces_a_connected_path(tmp_path):
    path = run(
        image_path=IMAGE,
        src=(60, 60),
        dst=(200, 190),
        save_dir=str(tmp_path),
        show=False,
        dpi=50,
    )

    assert path[0] == (60, 60)
    assert path[-1] == (200, 190)

    # Consecutive pixels must be 8-connected neighbors.
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        assert max(abs(r1 - r0), abs(c1 - c0)) == 1

    for name in ["fig1_gradient.png", "fig2_path.png", "fig3_comparison.png"]:
        assert (tmp_path / name).is_file()


def test_run_headless_with_waypoints_passes_through_them():
    path = run(
        image_path=IMAGE,
        src=(60, 60),
        via=[(30, 128)],
        dst=(60, 200),
        show=False,
    )

    assert (30, 128) in path


def test_run_follows_edges_better_than_a_straight_line():
    """The whole point of the project: the optimal path must stay on cheaper
    pixels than the naive segment between the same endpoints."""
    from src.cost_map import compute_cost_map, load_image
    from src.pathfinder import mean_pixel_cost, straight_line_path

    src, dst = (60, 60), (200, 190)
    path = run(image_path=IMAGE, src=src, dst=dst, show=False)

    cost_map = compute_cost_map(load_image(IMAGE), sigma=1.5, alpha=8.0)
    assert mean_pixel_cost(cost_map, path) < mean_pixel_cost(cost_map, straight_line_path(src, dst))


def test_run_downscales_large_images_and_remaps_coordinates():
    """Coordinates are expressed in the original image and must be remapped."""
    from src.cost_map import load_image

    image_path = "data/fruits/apple.jpg"
    height, width = load_image(image_path).shape
    max_size = 128
    src = (height // 4, width // 4)
    dst = (3 * height // 4, 3 * width // 4)

    path = run(
        image_path=image_path,
        src=src,
        dst=dst,
        max_size=max_size,
        show=False,
        compare=False,
    )

    scale = max_size / max(height, width)
    assert scale < 1  # the fixture image really is larger than max_size

    # Every pixel must live in the downscaled image...
    assert max(r for r, _ in path) < round(height * scale)
    assert max(c for _, c in path) < round(width * scale)
    # ...and the endpoints must be the remapped originals.
    assert path[0] == (round(src[0] * scale), round(src[1] * scale))
    assert path[-1] == (round(dst[0] * scale), round(dst[1] * scale))


def test_run_rejects_out_of_bounds_coordinates():
    with pytest.raises(ValueError, match="outside the image bounds"):
        run(image_path=IMAGE, src=(10, 10), dst=(10, 10_000), max_size=0, show=False)


def test_run_missing_image_raises():
    with pytest.raises(FileNotFoundError):
        run(image_path="data/nope.png", src=(0, 0), dst=(1, 1), show=False)


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--sigma", "-1"],
        ["--alpha", "0"],
        ["--alpha", "-2"],
        ["--grad-threshold", "-0.1"],
        ["--grad-threshold", "1.5"],
        ["--edge-weight", "0.3"],  # missing --edge-mode
        ["--edge-mode", "canny", "--edge-weight", "1.2"],
        ["--direction-weight", "-0.1"],
        ["--dpi", "0"],
        ["--max-size", "-10"],
    ],
)
def test_cli_rejects_invalid_numeric_flags(bad_flags):
    with pytest.raises(SystemExit):
        _parse_args(["--image", IMAGE, "--src", "1,1", "--dst", "5,5", "--no-show", *bad_flags])


def test_run_rejects_single_endpoint():
    with pytest.raises(ValueError, match="together"):
        run(image_path=IMAGE, src=(10, 10), show=False)


def test_run_computes_gradient_only_once(monkeypatch):
    calls = {"n": 0}
    orig = main_module.compute_gradient_components

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(main_module, "compute_gradient_components", counting)
    run(image_path=IMAGE, src=(60, 60), dst=(120, 120), show=False)
    assert calls["n"] == 1


def test_run_skips_figure_rendering_when_headless_without_save_dir(monkeypatch):
    import src.visualizer as viz

    def boom(*args, **kwargs):
        raise AssertionError("Figures should not be rendered when show=False and save_dir=None")

    monkeypatch.setattr(viz, "figure_image_and_gradient", boom)
    monkeypatch.setattr(viz, "figure_cost_and_path", boom)
    monkeypatch.setattr(viz, "figure_comparison", boom)

    path = run(image_path=IMAGE, src=(60, 60), dst=(100, 100), show=False, save_dir=None)
    assert path[0] == (60, 60)


def test_run_invalid_coords_does_not_write_fig1(tmp_path):
    out = tmp_path / "figs"
    with pytest.raises(ValueError, match="outside the image bounds"):
        run(image_path=IMAGE, src=(10, 10), dst=(9999, 10), save_dir=str(out), show=False)
    assert not out.exists()


def test_run_creates_missing_save_dir(tmp_path):
    nested = tmp_path / "a" / "b"
    run(
        image_path=IMAGE,
        src=(60, 60),
        dst=(100, 100),
        save_dir=str(nested),
        show=False,
        compare=False,
        dpi=40,
    )
    assert (nested / "fig1_gradient.png").is_file()
    assert (nested / "fig2_path.png").is_file()


def test_run_connectivity_4_beats_or_matches_4conn_baseline():
    from src.cost_map import compute_cost_map, load_image
    from src.pathfinder import path_edge_cost, straight_line_multipoint

    src, dst = (60, 60), (200, 190)
    path = run(image_path=IMAGE, connectivity=4, src=src, dst=dst, show=False)
    for (r0, c0), (r1, c1) in zip(path, path[1:], strict=False):
        assert abs(r1 - r0) + abs(c1 - c0) == 1

    cm = compute_cost_map(load_image(IMAGE), sigma=1.5, alpha=8.0)
    naive = straight_line_multipoint([src, dst], connectivity=4)
    assert path_edge_cost(cm, path) <= path_edge_cost(cm, naive)


def test_run_exports_contours_and_mask_and_supports_enriched_cost(tmp_path):
    json_p = tmp_path / "out.json"
    csv_p = tmp_path / "out.csv"
    npy_p = tmp_path / "out.npy"
    mask_p = tmp_path / "mask.png"

    path = run(
        image_path="data/synthetic/disc.png",
        src=(38, 128),
        via=[(128, 218), (218, 128), (128, 38)],
        dst=(38, 128),
        edge_mode="laplacian",
        edge_weight=0.2,
        direction_weight=0.2,
        export_contour_paths=[str(json_p), str(csv_p), str(npy_p)],
        export_mask_path=str(mask_p),
        show=False,
    )
    assert path[0] == path[-1] == (38, 128)
    data = json.loads(json_p.read_text(encoding="utf-8"))
    assert data["closed"] is True
    assert len(data["contour"]) == len(path)
    assert csv_p.read_text(encoding="utf-8").splitlines()[0] == "row,col"
    assert np.load(npy_p).shape == (len(path), 2)
    assert mask_p.is_file()


def test_run_closed_interactive_contour_uses_closed_baseline(monkeypatch, capsys):
    closed_wps = [(10, 10), (10, 40), (40, 40), (10, 10)]
    seen = {}
    orig_straight = main_module.straight_line_multipoint

    def spy_straight(waypoints, connectivity=8):
        seen["waypoints"] = list(waypoints)
        return orig_straight(waypoints, connectivity=connectivity)

    monkeypatch.setattr(
        main_module,
        "select_waypoints_interactively",
        lambda img, g, shape: (closed_wps, orig_straight(closed_wps)),
    )
    monkeypatch.setattr(main_module, "straight_line_multipoint", spy_straight)

    run(image_path=IMAGE, show=False)
    assert seen["waypoints"] == closed_wps
    assert "Naive path" in capsys.readouterr().out
