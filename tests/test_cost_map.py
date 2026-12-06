import numpy as np
import pytest

from src.cost_map import (
    compute_cost_map,
    compute_edge_cost_feature,
    compute_gradient_components,
    compute_gradient_map,
    compute_laplacian_zero_crossing,
    cost_map_from_gradient,
    downscale_to_max_size,
    load_image,
)


def _step_image(size: int = 20) -> np.ndarray:
    """Image with a sharp vertical edge in the middle (half black, half white)."""
    img = np.zeros((size, size), dtype=float)
    img[:, size // 2 :] = 1.0
    return img


def test_compute_gradient_map_range_and_shape():
    img = _step_image()
    grad = compute_gradient_map(img, sigma=1.0)

    assert grad.shape == img.shape
    assert grad.min() >= 0.0
    assert grad.max() <= 1.0 + 1e-9


def test_compute_gradient_map_uniform_image_has_zero_gradient():
    img = np.full((10, 10), 0.5)
    grad = compute_gradient_map(img, sigma=1.0)

    assert np.allclose(grad, 0.0)


def test_compute_cost_map_uniform_image_has_cost_one():
    img = np.full((10, 10), 0.5)
    cost = compute_cost_map(img, sigma=1.0, alpha=8.0)

    assert np.allclose(cost, 1.0)


def test_compute_cost_map_range():
    img = _step_image()
    cost = compute_cost_map(img, sigma=1.0, alpha=8.0)

    assert cost.min() > 0.0
    assert cost.max() <= 1.0 + 1e-9


def test_compute_cost_map_edge_has_lower_cost_than_interior():
    img = _step_image(size=40)
    cost = compute_cost_map(img, sigma=1.0, alpha=8.0)

    edge_cost = cost[20, 20]  # on the edge
    interior_cost = cost[20, 5]  # homogeneous area

    assert edge_cost < interior_cost


def test_grad_threshold_flattens_weak_gradients():
    img = _step_image(size=40)
    grad = compute_gradient_map(img, sigma=1.0)
    weak_threshold = grad.max() + 0.01  # threshold above the strongest gradient

    cost_no_threshold = compute_cost_map(img, sigma=1.0, alpha=8.0, grad_threshold=0.0)
    cost_thresholded = compute_cost_map(img, sigma=1.0, alpha=8.0, grad_threshold=weak_threshold)

    # With a threshold above all gradients, no edge is detected anymore,
    # so the cost must be uniformly 1.0.
    assert np.allclose(cost_thresholded, 1.0)
    # Without thresholding, there is indeed a lower-cost edge.
    assert cost_no_threshold.min() < 1.0


def test_grad_threshold_zero_is_noop():
    img = _step_image()
    cost_default = compute_cost_map(img, sigma=1.0, alpha=8.0)
    cost_explicit_zero = compute_cost_map(img, sigma=1.0, alpha=8.0, grad_threshold=0.0)

    assert np.array_equal(cost_default, cost_explicit_zero)


def test_load_image_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_image("data/does_not_exist.png")


def test_load_image_returns_normalized_grayscale(tmp_path):
    from skimage.io import imsave

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, 8:] = 255
    path = tmp_path / "synthetic.png"
    imsave(str(path), rgb)

    gray = load_image(str(path))

    assert gray.shape == (16, 16)
    assert gray.min() >= 0.0
    assert gray.max() <= 1.0


def test_downscale_to_max_size_shrinks_largest_side():
    img = np.zeros((400, 200))
    resized, scale = downscale_to_max_size(img, max_size=100)

    assert max(resized.shape) == 100
    assert resized.shape == (100, 50)
    assert scale == pytest.approx(0.25)


def test_downscale_to_max_size_is_noop_for_small_images():
    img = _step_image(size=20)
    resized, scale = downscale_to_max_size(img, max_size=100)

    assert scale == 1.0
    assert resized is img


def test_downscale_to_max_size_disabled_by_zero():
    img = np.zeros((400, 200))
    resized, scale = downscale_to_max_size(img, max_size=0)

    assert scale == 1.0
    assert resized.shape == img.shape


def test_downscale_keeps_values_in_range():
    img = _step_image(size=300)
    resized, _ = downscale_to_max_size(img, max_size=64)

    assert resized.min() >= 0.0
    assert resized.max() <= 1.0


def test_downscale_never_produces_empty_image():
    img = np.zeros((1000, 3))
    resized, _ = downscale_to_max_size(img, max_size=10)

    assert resized.shape[0] >= 1 and resized.shape[1] >= 1


def test_load_image_handles_rgba(tmp_path):
    from skimage.io import imsave

    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[:, 8:, 0] = 255
    path = tmp_path / "rgba.png"
    imsave(str(path), rgba)

    gray = load_image(str(path))

    assert gray.shape == (16, 16)
    assert 0.0 <= gray.min() <= gray.max() <= 1.0


def test_load_image_handles_16bit_grayscale(tmp_path):
    from skimage.io import imsave

    img = np.linspace(0, 65535, 256 * 256, dtype=np.uint16).reshape(256, 256)
    path = tmp_path / "gray16.png"
    imsave(str(path), img)

    gray = load_image(str(path))

    assert gray.shape == (256, 256)
    assert gray.max() <= 1.0
    assert gray.min() >= 0.0


def test_load_image_as_color_preserves_rgb(tmp_path):
    from skimage.io import imsave

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, 8:, 0] = 255
    path = tmp_path / "color.png"
    imsave(str(path), rgb, check_contrast=False)

    loaded = load_image(str(path), as_gray=False)
    assert loaded.shape == (16, 16, 3)
    assert loaded.dtype == np.float64
    assert 0.0 <= loaded.min() <= loaded.max() <= 1.0


def test_load_image_grayscale_alpha_composites_over_white(tmp_path):
    from skimage.io import imsave

    la = np.zeros((8, 8, 2), dtype=np.uint8)
    # Left half: black pixel, fully transparent -> should composite to white (1.0)
    # Right half: black pixel, fully opaque -> should remain black (0.0)
    la[:, 4:, 1] = 255
    path = tmp_path / "la.png"
    imsave(str(path), la, check_contrast=False)

    gray = load_image(str(path))
    assert gray.shape == (8, 8)
    assert np.allclose(gray[:, :4], 1.0)
    assert np.allclose(gray[:, 4:], 0.0)


def test_load_image_signed_int16_rescales_to_unit_interval(tmp_path):
    from skimage.io import imsave

    signed = np.linspace(-1000, 1000, 16 * 16, dtype=np.int16).reshape(16, 16)
    path = tmp_path / "signed.tif"
    imsave(str(path), signed, check_contrast=False)

    gray = load_image(str(path))
    assert gray.min() == pytest.approx(0.0)
    assert gray.max() == pytest.approx(1.0)


def test_downscale_supports_rgb_images():
    rgb = np.zeros((200, 100, 3), dtype=np.float64)
    resized, scale = downscale_to_max_size(rgb, max_size=50)

    assert resized.shape == (50, 25, 3)
    assert scale == pytest.approx(0.25)


def test_cielab_gradient_detects_isoluminant_color_edge():
    """Two colors with identical BT.709 luminance produce a strong CIELAB edge."""
    rgb = np.zeros((24, 24, 3), dtype=np.float64)
    # Match rgb2gray weights (~0.2125 R + 0.7154 G + 0.0721 B):
    rgb[:, :12] = (1.0, 0.0, 0.0)  # luminance ~0.2125
    rgb[:, 12:] = (0.0, 0.2125 / 0.7154, 0.0)  # same luminance, green hue

    mag_color, ugr, ugc = compute_gradient_components(rgb, sigma=1.0, use_color=True)
    # Edge is vertical (between cols 11 and 12), so gradient points along columns.
    assert mag_color[12, 12] > 0.5
    assert abs(ugc[12, 12]) > 0.95
    assert abs(ugr[12, 12]) < 0.1


def test_laplacian_and_canny_edge_features_mark_step_edge():
    img = _step_image(size=40)
    log_feat = compute_laplacian_zero_crossing(img, sigma=1.5)
    canny_feat = compute_edge_cost_feature(img, mode="canny", sigma=1.5)

    assert set(np.unique(log_feat)).issubset({0.0, 1.0})
    assert log_feat[20, 18:22].min() == 0.0
    assert log_feat[20, 2] == 1.0

    assert canny_feat is not None
    assert canny_feat[20, 18:22].min() == 0.0
    assert canny_feat[20, 2] == 1.0


def test_cost_map_from_gradient_avoids_underflow_and_validates():
    img = _step_image(size=20)
    grad = compute_gradient_map(img, sigma=1.0)
    cost_reused = cost_map_from_gradient(grad, alpha=8.0)
    cost_direct = compute_cost_map(img, sigma=1.0, alpha=8.0)
    assert np.array_equal(cost_reused, cost_direct)

    cost_extreme = cost_map_from_gradient(grad, alpha=1000.0)
    assert cost_extreme.min() > 0.0

    with pytest.raises(ValueError):
        cost_map_from_gradient(grad, alpha=0.0)
    with pytest.raises(ValueError):
        cost_map_from_gradient(grad, edge_weight=1.5)
    with pytest.raises(ValueError):
        compute_gradient_map(img, sigma=-1.0)
    with pytest.raises(ValueError):
        compute_edge_cost_feature(img, mode="invalid")  # type: ignore[arg-type]
