"""
cost_map.py — Computes the cost map from the image gradient.

The cost of a pixel is w = exp(-alpha * |gradient I|), i.e.:
  - cost close to 0  -> strong gradient (edge)
  - cost close to 1  -> weak gradient (homogeneous interior)

Dijkstra will therefore favor paths that follow the edges.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import img_as_float
from skimage.color import rgb2gray, rgba2rgb
from skimage.filters import gaussian, sobel
from skimage.io import imread
from skimage.transform import resize


def load_image(path: str) -> np.ndarray:
    """
    Loads an image and converts it to grayscale float [0, 1].

    Handles 8- and 16-bit grayscale, RGB and RGBA inputs.

    Parameters
    ----------
    path : str
        Path to the image (JPEG, PNG, TIFF...).

    Returns
    -------
    np.ndarray
        Grayscale image, values in [0, 1], shape (H, W).

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    img = imread(path)

    if img.ndim == 2:
        return img_as_float(img)

    if img.ndim == 3:
        channels = img.shape[-1]
        if channels == 4:
            return rgb2gray(rgba2rgb(img_as_float(img)))
        if channels == 3:
            return rgb2gray(img_as_float(img))
        if channels == 2:  # grayscale + alpha
            return img_as_float(img[..., 0])

    raise ValueError(f"Unsupported image shape {img.shape} for {path}")


def downscale_to_max_size(gray: np.ndarray, max_size: int) -> tuple[np.ndarray, float]:
    """
    Downscales an image so that its largest side is at most `max_size` pixels.

    The pixel graph holds one node per pixel, so memory and runtime grow
    linearly with the pixel count: a 8 Mpx photo builds a 32 M-edge graph and
    peaks around 3 GB of RAM. Downscaling keeps interactive use practical
    while preserving the contours the algorithm relies on.

    Parameters
    ----------
    gray : np.ndarray, shape (H, W)
        Grayscale image [0, 1].
    max_size : int
        Maximum length of the largest side. Values <= 0 disable downscaling.

    Returns
    -------
    (np.ndarray, float)
        The (possibly unchanged) image, and the scale factor applied.
        A factor of 1.0 means the image was returned untouched.
        Coordinates map as: downscaled = round(original * scale).
    """
    H, W = gray.shape
    longest = max(H, W)

    if max_size <= 0 or longest <= max_size:
        return gray, 1.0

    scale = max_size / longest
    new_shape = (max(1, round(H * scale)), max(1, round(W * scale)))
    resized = resize(gray, new_shape, anti_aliasing=True, preserve_range=True)
    return resized.astype(gray.dtype, copy=False), scale


def compute_gradient_map(gray: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Computes the gradient map (Sobel magnitude) after Gaussian smoothing.

    Parameters
    ----------
    gray : np.ndarray
        Grayscale image [0, 1].
    sigma : float
        Standard deviation of the pre-smoothing Gaussian filter.

    Returns
    -------
    np.ndarray
        Gradient map normalized to [0, 1], shape (H, W).
    """
    smoothed = gaussian(gray, sigma=sigma)
    grad = sobel(smoothed)

    # Normalize to [0, 1]
    g_min, g_max = grad.min(), grad.max()
    if g_max > g_min:
        grad = (grad - g_min) / (g_max - g_min)

    return grad


def compute_cost_map(
    gray: np.ndarray,
    sigma: float = 1.0,
    alpha: float = 8.0,
    grad_threshold: float = 0.0,
) -> np.ndarray:
    """
    Computes the cost map: w(i,j) = exp(-alpha * |gradient I(i,j)|).

    Pixels on strong edges have a cost close to 0 (~e^-alpha),
    homogeneous interior pixels have a cost close to 1.0.
    The edge/interior contrast is exponential (~e^alpha times), which
    forces Dijkstra to follow contours even over long distances.

    Parameters
    ----------
    gray : np.ndarray
        Grayscale image [0, 1].
    sigma : float
        Smoothing parameter before computing the gradient.
    alpha : float
        Controls the penalty for edge-free areas. Recommended value: 5-10.
    grad_threshold : float
        Threshold in [0, 1]: normalized gradients below this threshold
        are set to 0 before the cost is computed, which neutralizes
        weak edges (shadows, noise) by giving them a cost close to 1
        instead of a slight advantage. 0.0 disables thresholding (default).

    Returns
    -------
    np.ndarray
        Cost map in (0, 1], shape (H, W), dtype float64.
        float64 is deliberate: scipy.sparse.csgraph converts edge weights to
        float64 internally, so storing float32 would only add a conversion copy.
    """
    grad = compute_gradient_map(gray, sigma=sigma)
    if grad_threshold > 0:
        grad = np.where(grad < grad_threshold, 0.0, grad)
    cost = np.exp(-alpha * grad)
    return cost.astype(np.float64)
