"""
cost_map.py — Computes the cost map from image edges.

By default, pixel cost is w = exp(-alpha * |gradient I|), i.e.:
  - cost close to 0  -> strong gradient (edge)
  - cost close to 1  -> weak gradient (homogeneous interior)

Optional Intelligent Scissors (Mortensen & Barrett, 1995) features:
  - CIELAB perceptual color gradient (Di Zenzo principal orientation) for RGB images
  - Laplacian zero-crossing or Canny edge localization term blended with `edge_weight`
  - Unit gradient direction vectors to penalize transitions crossing an edge orthogonally
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import laplace
from skimage.color import rgb2gray, rgb2lab, rgba2rgb
from skimage.feature import canny
from skimage.filters import gaussian, sobel_h, sobel_v
from skimage.io import imread
from skimage.transform import resize
from skimage.util import img_as_float

EdgeMode = Literal["none", "laplacian", "canny"]
_MIN_COST = float(np.finfo(np.float64).tiny)


def load_image(path: str, *, as_gray: bool = True) -> np.ndarray:
    """
    Loads an image and converts it to float64 in [0, 1].

    Handles 8- and 16-bit grayscale, grayscale+alpha, RGB and RGBA inputs.
    Signed integer images (e.g. int16 medical TIFFs) are linearly rescaled
    from their value range into [0, 1]. Alpha channels are composited over
    a white background so transparent regions behave consistently across
    RGBA and grayscale+alpha files.

    Parameters
    ----------
    path : str
        Path to the image (JPEG, PNG, TIFF...).
    as_gray : bool
        If True (default), returns a 2D grayscale image of shape (H, W).
        If False, preserves RGB images as shape (H, W, 3) (grayscale inputs
        are still returned as shape (H, W)).

    Returns
    -------
    np.ndarray
        Float64 image with values in [0, 1], shape (H, W) or (H, W, 3).

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the image has an unsupported number of dimensions or channels.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    img = imread(path)

    if np.issubdtype(img.dtype, np.signedinteger):
        arr = img.astype(np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        img_f = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
    else:
        img_f = img_as_float(img).astype(np.float64, copy=False)

    if img_f.ndim == 2:
        return np.clip(img_f, 0.0, 1.0)

    if img_f.ndim == 3:
        channels = img_f.shape[-1]
        if channels == 4:
            rgb = np.clip(rgba2rgb(img_f), 0.0, 1.0).astype(np.float64, copy=False)
            return rgb2gray(rgb).astype(np.float64, copy=False) if as_gray else rgb
        if channels == 3:
            rgb = np.clip(img_f, 0.0, 1.0)
            return rgb2gray(rgb).astype(np.float64, copy=False) if as_gray else rgb
        if channels == 2:  # grayscale + alpha, composited over white like rgba2rgb
            gray_ch = np.clip(img_f[..., 0], 0.0, 1.0)
            alpha_ch = np.clip(img_f[..., 1], 0.0, 1.0)
            return gray_ch * alpha_ch + (1.0 - alpha_ch)

    raise ValueError(f"Unsupported image shape {img.shape} for {path}")


def downscale_to_max_size(image: np.ndarray, max_size: int) -> tuple[np.ndarray, float]:
    """
    Downscales an image so that its largest side is at most `max_size` pixels.

    The pixel graph holds one node per pixel, so memory and runtime grow
    linearly with the pixel count: an 8 Mpx photo builds a 32 M-edge graph and
    peaks around 1.6 GB of RAM (with preallocated int32 CSR arrays). Downscaling
    keeps interactive use practical while preserving the contours the algorithm
    relies on.

    Parameters
    ----------
    image : np.ndarray, shape (H, W) or (H, W, C)
        Grayscale or color image in [0, 1].
    max_size : int
        Maximum length of the largest side. Values <= 0 disable downscaling.

    Returns
    -------
    (np.ndarray, float)
        The (possibly unchanged) image, and the scale factor applied.
        A factor of 1.0 means the image was returned untouched.
        Coordinates map as: downscaled = round(original * scale).
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}.")

    H, W = image.shape[:2]
    longest = max(H, W)

    if max_size <= 0 or longest <= max_size:
        return image, 1.0

    scale = max_size / longest
    new_hw = (max(1, round(H * scale)), max(1, round(W * scale)))
    new_shape = new_hw if image.ndim == 2 else (*new_hw, image.shape[2])
    resized = resize(image, new_shape, anti_aliasing=True, preserve_range=True)
    return np.clip(resized, 0.0, 1.0).astype(image.dtype, copy=False), scale


def compute_gradient_components(
    image: np.ndarray,
    sigma: float = 1.0,
    use_color: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the normalized Sobel gradient magnitude and unit direction vectors.

    For RGB images with `use_color=True`, converts to perceptual CIELAB and
    computes the Di Zenzo (1986) color gradient magnitude and principal
    orientation across (L*, a*, b*).

    Parameters
    ----------
    image : np.ndarray, shape (H, W) or (H, W, 3)
        Input image with values in [0, 1].
    sigma : float
        Standard deviation of the pre-smoothing Gaussian filter (>= 0).
    use_color : bool
        If True and `image` is RGB (H, W, 3), computes the CIELAB gradient
        instead of luminance-only gradient.

    Returns
    -------
    (magnitude, unit_gr, unit_gc) : tuple of np.ndarray, each shape (H, W)
        - `magnitude`: normalized gradient magnitude in [0, 1].
        - `unit_gr`, `unit_gc`: unit gradient vector components along (row, col),
          orthogonal to the local edge tangent (zero where gradient vanishes).
    """
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be a finite number >= 0, got {sigma}.")

    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError(f"Expected 3 RGB channels for 3D image, got shape {image.shape}.")
        if use_color:
            lab = rgb2lab(np.clip(image, 0.0, 1.0))
            g_rr = np.zeros(image.shape[:2], dtype=np.float64)
            g_cc = np.zeros(image.shape[:2], dtype=np.float64)
            g_rc = np.zeros(image.shape[:2], dtype=np.float64)
            for ch in range(3):
                smoothed = gaussian(lab[..., ch], sigma=sigma) if sigma > 0 else lab[..., ch]
                # sobel_h measures horizontal edges -> derivative along rows;
                # sobel_v measures vertical edges -> derivative along columns.
                gr = sobel_h(smoothed)
                gc = sobel_v(smoothed)
                g_rr += gr * gr
                g_cc += gc * gc
                g_rc += gr * gc

            raw_mag = np.sqrt(g_rr + g_cc)
            theta = 0.5 * np.arctan2(2.0 * g_rc, g_rr - g_cc)
            nonzero = raw_mag > 0
            unit_gr = np.where(nonzero, np.cos(theta), 0.0)
            unit_gc = np.where(nonzero, np.sin(theta), 0.0)
        else:
            gray = rgb2gray(np.clip(image, 0.0, 1.0))
            return compute_gradient_components(gray, sigma=sigma, use_color=False)
    elif image.ndim == 2:
        arr = np.asarray(image, dtype=np.float64)
        smoothed = gaussian(arr, sigma=sigma) if sigma > 0 else arr
        gr = sobel_h(smoothed)
        gc = sobel_v(smoothed)
        raw_mag = np.hypot(gr, gc)
        nonzero = raw_mag > 0
        unit_gr = np.divide(gr, raw_mag, out=np.zeros_like(gr), where=nonzero)
        unit_gc = np.divide(gc, raw_mag, out=np.zeros_like(gc), where=nonzero)
    else:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}.")

    g_min, g_max = float(raw_mag.min()), float(raw_mag.max())
    if g_max > g_min:
        magnitude = (raw_mag - g_min) / (g_max - g_min)
    else:
        magnitude = np.zeros_like(raw_mag, dtype=np.float64)

    return magnitude, unit_gr, unit_gc


def compute_gradient_map(
    image: np.ndarray,
    sigma: float = 1.0,
    use_color: bool = False,
) -> np.ndarray:
    """
    Computes the normalized Sobel gradient magnitude after Gaussian smoothing.

    Parameters
    ----------
    image : np.ndarray
        Grayscale (H, W) or RGB (H, W, 3) image in [0, 1].
    sigma : float
        Standard deviation of the pre-smoothing Gaussian filter (>= 0).
    use_color : bool
        If True and `image` is RGB, computes the perceptual CIELAB gradient.

    Returns
    -------
    np.ndarray
        Gradient map normalized to [0, 1], shape (H, W).
    """
    magnitude, _, _ = compute_gradient_components(image, sigma=sigma, use_color=use_color)
    return magnitude


def compute_laplacian_zero_crossing(gray: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Detects Laplacian-of-Gaussian (LoG) zero-crossing pixels.

    Returns a float64 binary cost feature `f_Z` in {0.0, 1.0} following
    Mortensen & Barrett (1995): 0.0 on a zero-crossing (edge centerline),
    1.0 elsewhere.
    """
    if gray.ndim == 3:
        gray = rgb2gray(np.clip(gray, 0.0, 1.0))
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be a finite number >= 0, got {sigma}.")

    arr = np.asarray(gray, dtype=np.float64)
    smoothed = gaussian(arr, sigma=sigma) if sigma > 0 else arr
    log_img = laplace(smoothed)

    # Zero-crossing where a pixel has opposite sign from an orthogonal neighbor
    # and lies on the smaller-magnitude side of the transition (1-pixel localization).
    zc = np.zeros(log_img.shape, dtype=bool)
    if log_img.shape[0] > 1:
        top, bot = log_img[:-1, :], log_img[1:, :]
        cross_v = (top * bot) < 0
        zc[:-1, :] |= cross_v & (np.abs(top) <= np.abs(bot))
        zc[1:, :] |= cross_v & (np.abs(bot) < np.abs(top))
    if log_img.shape[1] > 1:
        left, right = log_img[:, :-1], log_img[:, 1:]
        cross_h = (left * right) < 0
        zc[:, :-1] |= cross_h & (np.abs(left) <= np.abs(right))
        zc[:, 1:] |= cross_h & (np.abs(right) < np.abs(left))

    # Ignore zero-crossings caused by floating-point noise in flat regions.
    mag_max = float(np.abs(log_img).max())
    if mag_max == 0.0:
        return np.ones(log_img.shape, dtype=np.float64)
    eps = mag_max * 1e-6
    if log_img.shape[0] > 1:
        diff_v = np.abs(log_img[:-1, :] - log_img[1:, :])
    else:
        diff_v = np.zeros((0, log_img.shape[1]))
    if log_img.shape[1] > 1:
        diff_h = np.abs(log_img[:, :-1] - log_img[:, 1:])
    else:
        diff_h = np.zeros((log_img.shape[0], 0))
    strong = np.zeros(log_img.shape, dtype=bool)
    if diff_v.size:
        strong[:-1, :] |= diff_v > eps
        strong[1:, :] |= diff_v > eps
    if diff_h.size:
        strong[:, :-1] |= diff_h > eps
        strong[:, 1:] |= diff_h > eps
    zc &= strong

    return np.where(zc, 0.0, 1.0).astype(np.float64)


def compute_edge_cost_feature(
    image: np.ndarray,
    mode: EdgeMode = "none",
    sigma: float = 1.0,
) -> np.ndarray | None:
    """
    Computes an auxiliary binary edge localization cost in {0.0, 1.0}.

    Returns None when `mode == "none"`.
    """
    if mode == "none":
        return None
    gray = rgb2gray(np.clip(image, 0.0, 1.0)) if image.ndim == 3 else np.asarray(image, dtype=float)
    if mode == "laplacian":
        return compute_laplacian_zero_crossing(gray, sigma=sigma)
    if mode == "canny":
        edges = canny(gray, sigma=sigma)
        return np.where(edges, 0.0, 1.0).astype(np.float64)
    raise ValueError(f"Unsupported edge_mode {mode!r}; expected 'none', 'laplacian', or 'canny'.")


def cost_map_from_gradient(
    gradient: np.ndarray,
    alpha: float = 8.0,
    grad_threshold: float = 0.0,
    edge_feature: np.ndarray | None = None,
    edge_weight: float = 0.0,
) -> np.ndarray:
    """
    Converts a precomputed normalized gradient map into a cost map in (0, 1].

    Use this helper when you already computed the gradient (e.g. for plotting
    Figure 1) to avoid running Gaussian + Sobel twice.

    Parameters
    ----------
    gradient : np.ndarray, shape (H, W)
        Normalized gradient magnitude in [0, 1].
    alpha : float
        Edge sensitivity (> 0): f_G = exp(-alpha * grad).
    grad_threshold : float
        Normalized gradients strictly below this value (>= 0) are zeroed out.
    edge_feature : np.ndarray, shape (H, W), optional
        Auxiliary edge cost feature in [0, 1] (0 on edge, 1 off edge), e.g.
        from `compute_edge_cost_feature`.
    edge_weight : float
        Blending factor in [0, 1] between gradient cost (1 - w) and
        `edge_feature` (w). Ignored if `edge_feature` is None.

    Returns
    -------
    np.ndarray
        Cost map strictly in (0, 1], shape (H, W), dtype float64.
    """
    if gradient.ndim != 2:
        raise ValueError(f"Expected a 2D gradient map, got shape {gradient.shape}.")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha must be a finite number > 0, got {alpha}.")
    if not math.isfinite(grad_threshold) or grad_threshold < 0:
        raise ValueError(f"grad_threshold must be a finite number >= 0, got {grad_threshold}.")
    if not math.isfinite(edge_weight) or not (0.0 <= edge_weight <= 1.0):
        raise ValueError(f"edge_weight must be in [0, 1], got {edge_weight}.")

    grad = np.asarray(gradient, dtype=np.float64)
    if grad_threshold > 0:
        grad = np.where(grad < grad_threshold, 0.0, grad)

    cost = np.exp(-alpha * grad)
    if edge_feature is not None and edge_weight > 0.0:
        if edge_feature.shape != grad.shape:
            raise ValueError(
                f"edge_feature shape {edge_feature.shape} does not match "
                f"gradient shape {grad.shape}."
            )
        cost = (1.0 - edge_weight) * cost + edge_weight * edge_feature

    # Guard against float64 underflow for very large alpha (e.g. alpha >= 746).
    return np.clip(cost, _MIN_COST, 1.0).astype(np.float64, copy=False)


def compute_cost_map(
    image: np.ndarray,
    sigma: float = 1.0,
    alpha: float = 8.0,
    grad_threshold: float = 0.0,
    *,
    gradient: np.ndarray | None = None,
    use_color: bool = False,
    edge_mode: EdgeMode = "none",
    edge_weight: float = 0.0,
) -> np.ndarray:
    """
    Computes the pixel cost map in (0, 1].

    Base cost: c(i, j) = exp(-alpha * |gradient I(i, j)|).
    When `edge_mode` is ``"laplacian"`` or ``"canny"`` and `edge_weight > 0`,
    blends in the binary edge localization term `f_Z`:
        c(i, j) = (1 - edge_weight) * exp(-alpha * |grad|) + edge_weight * f_Z.

    Returns float64 deliberately: `scipy.sparse.csgraph` operates on float64
    internally, so storing float32 would only add a conversion copy.
    """
    grad = (
        gradient
        if gradient is not None
        else compute_gradient_map(image, sigma=sigma, use_color=use_color)
    )
    edge_feature = (
        compute_edge_cost_feature(image, mode=edge_mode, sigma=sigma)
        if edge_mode != "none" and edge_weight > 0.0
        else None
    )
    return cost_map_from_gradient(
        grad,
        alpha=alpha,
        grad_threshold=grad_threshold,
        edge_feature=edge_feature,
        edge_weight=edge_weight,
    )
