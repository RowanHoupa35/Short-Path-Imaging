"""Unit tests for contour/mask exports (src/exporter.py) and segmentation metrics."""

import csv
import json

import numpy as np
import pytest
from skimage.io import imread

from src.exporter import (
    contour_to_mask,
    export_contour,
    export_mask_png,
    is_closed_contour,
)
from src.metrics import (
    contour_hausdorff_distance,
    dice_coefficient,
    evaluate_disc,
    iou_score,
    radial_errors_to_circle,
    reference_disc_mask,
)


def _square_contour(r0: int = 2, c0: int = 2, size: int = 4) -> list[tuple[int, int]]:
    r1, c1 = r0 + size, c0 + size
    pts: list[tuple[int, int]] = []
    pts.extend((r0, c) for c in range(c0, c1))
    pts.extend((r, c1) for r in range(r0, r1))
    pts.extend((r1, c) for c in range(c1, c0, -1))
    pts.extend((r, c0) for r in range(r1, r0, -1))
    pts.append((r0, c0))
    return pts


def test_is_closed_contour():
    assert is_closed_contour(_square_contour())
    assert not is_closed_contour([(0, 0), (0, 1), (1, 1)])
    assert not is_closed_contour([(0, 0), (0, 1), (0, 0)])


def test_export_contour_json_csv_npy_roundtrip(tmp_path):
    contour = _square_contour()

    p_json = export_contour(
        contour,
        tmp_path / "nested" / "c.json",
        waypoints=[(2, 2), (2, 6), (6, 6), (6, 2), (2, 2)],
        image_shape=(10, 10),
        metadata={"alpha": 8.0},
    )
    payload = json.loads(p_json.read_text(encoding="utf-8"))
    assert payload["closed"] is True
    assert payload["num_pixels"] == len(contour)
    assert [tuple(pt) for pt in payload["contour"]] == contour
    assert payload["image_shape"] == [10, 10]
    assert payload["metadata"]["alpha"] == 8.0

    p_csv = export_contour(contour, tmp_path / "c.csv")
    with p_csv.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["row", "col"]
    assert [(int(r), int(c)) for r, c in rows[1:]] == contour

    p_npy = export_contour(contour, tmp_path / "c.npy")
    arr = np.load(p_npy)
    assert arr.dtype == np.int32
    assert arr.shape == (len(contour), 2)
    assert [tuple(map(int, row)) for row in arr] == contour


def test_export_contour_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match="Unsupported contour export format"):
        export_contour([(0, 0), (0, 1)], tmp_path / "c.xml")


def test_contour_to_mask_and_png_export(tmp_path):
    contour = _square_contour(r0=2, c0=2, size=4)
    mask = contour_to_mask(contour, (10, 10))

    assert mask.dtype == bool
    assert mask.shape == (10, 10)
    assert mask[4, 4]  # interior pixel filled
    assert mask[2, 2] and mask[6, 6]  # boundary pixels preserved
    assert not mask[0, 0] and not mask[9, 9]

    out = export_mask_png(contour, (10, 10), tmp_path / "masks" / "sq.png")
    saved = imread(out)
    assert set(np.unique(saved)) == {0, 255}
    assert np.array_equal(saved > 0, mask)


def test_contour_to_mask_rejects_open_or_out_of_bounds():
    with pytest.raises(ValueError, match="closed contour"):
        contour_to_mask([(0, 0), (0, 5), (5, 5)], (10, 10))
    with pytest.raises(ValueError, match="outside image bounds"):
        contour_to_mask([(0, 0), (0, 12), (5, 5), (0, 0)], (10, 10))


def test_dice_iou_hausdorff_and_radial_errors():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[2:6, 2:6] = True  # 16 px
    b[2:6, 4:8] = True  # 16 px, overlap 8 px

    assert dice_coefficient(a, a) == pytest.approx(1.0)
    assert iou_score(a, a) == pytest.approx(1.0)
    assert dice_coefficient(a, b) == pytest.approx(0.5)
    assert iou_score(a, b) == pytest.approx(8.0 / 24.0)

    empty = np.zeros((4, 4), dtype=bool)
    assert dice_coefficient(empty, empty) == 1.0
    assert iou_score(empty, empty) == 1.0

    # Exact 4-point contour on radius 10 around (20, 20).
    pts = [(10, 20), (20, 30), (30, 20), (20, 10), (10, 20)]
    mean_e, max_e = radial_errors_to_circle(pts, (20, 20), 10.0)
    assert mean_e == pytest.approx(0.0)
    assert max_e == pytest.approx(0.0)

    sq = _square_contour(r0=2, c0=2, size=4)
    gt = np.zeros((10, 10), dtype=bool)
    gt[2:7, 2:7] = True
    assert contour_hausdorff_distance(sq, gt) == pytest.approx(0.0)


def test_evaluate_disc_reaches_high_accuracy():
    gt = reference_disc_mask((256, 256), radius=90.0)
    assert gt[128, 128] and not gt[0, 0]

    metrics = evaluate_disc()
    assert metrics["dice"] > 0.985
    assert metrics["iou"] > 0.97
    assert metrics["hausdorff_px"] <= 2.5
    assert metrics["mean_radial_err_px"] < 1.0
