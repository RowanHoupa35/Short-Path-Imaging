"""End-to-end tests of the CLI and the non-interactive pipeline."""

import argparse

import matplotlib

matplotlib.use("Agg")  # no display in CI

import pytest  # noqa: E402

from main import _parse_args, parse_pixel, rescale_pixel, run  # noqa: E402

IMAGE = "data/mri/brain_axial_05.png"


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
    assert mean_pixel_cost(cost_map, path) < mean_pixel_cost(
        cost_map, straight_line_path(src, dst)
    )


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
