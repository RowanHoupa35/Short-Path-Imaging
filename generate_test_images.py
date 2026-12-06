"""
generate_test_images.py — (Re)generates the images in data/.

  data/ct/        10 axial head CT slices from skimage.data.brain()
                  (fetched via pooch on first run, then cached locally)
  data/synthetic/ a synthetic disc, always available, used as an offline demo
  data/fruits/    photographs downloaded from Wikimedia Commons

Every downloaded file is downscaled to keep the repository light, and its
author and licence are fetched from the Commons API and written to
data/ATTRIBUTIONS.md. The CC BY / CC BY-SA licences used by these photographs
*require* attribution, so redistributing them without that file would not be
compliant.

Usage
-----
    python generate_test_images.py            # everything
    python generate_test_images.py --offline  # skip Wikimedia downloads
"""

from __future__ import annotations

import argparse
import html
import json
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from skimage import data as skdata
from skimage.io import imread, imsave
from skimage.transform import resize

ROOT = Path(__file__).parent / "data"
ROOT_CT = ROOT / "ct"
ROOT_FRUITS = ROOT / "fruits"
ROOT_SYNTHETIC = ROOT / "synthetic"
ATTRIBUTIONS = ROOT / "ATTRIBUTIONS.md"

# Largest side of the stored photographs. The pixel graph has one node per
# pixel, so multi-megapixel sources are neither needed nor wanted here.
MAX_SIZE = 1024

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "shortest-path-imaging/1.0 (educational project)"}

# Wikimedia Commons file names (not raw URLs: the API resolves them, which
# keeps the licence metadata and the download in sync).
FRUIT_FILES = {
    "apple.jpg": "Red Apple.jpg",
    "banana.jpg": "Banana-Single.jpg",
    "orange.jpg": "Orange-Fruit-Pieces.jpg",
    "strawberry.jpg": "PerfectStrawberry.jpg",
    "lemon.jpg": "Lemons.jpg",
}

LICENCE_URLS = {
    "CC BY 2.0": "https://creativecommons.org/licenses/by/2.0/",
    "CC BY-SA 3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
}


def _clean_metadata_text(text: str) -> str:
    """Strips HTML tags, unescapes entities, collapses whitespace and escapes `|`."""
    no_tags = re.sub(r"<[^>]+>", " ", str(text))
    unescaped = html.unescape(no_tags)
    collapsed = re.sub(r"\s+", " ", unescaped).strip()
    return collapsed.replace("|", r"\|")


def fetch_commons_metadata(titles: list[str]) -> dict[str, dict[str, str]]:
    """
    Returns ``{requested title: {url, licence, licence_url, author, description_url}}``.

    `url` points at a MAX_SIZE-wide thumbnail rather than the original file:
    Wikimedia rate-limits bulk downloads of full-resolution originals, and
    this project has no use for them.
    """
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": str(MAX_SIZE),
            "titles": "|".join(f"File:{t}" for t in titles),
        }
    )
    request = urllib.request.Request(f"{COMMONS_API}?{query}", headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)

    query_data = payload.get("query", {})
    normalized_map: dict[str, str] = {}
    for item in query_data.get("normalized", []):
        from_t = item["from"].removeprefix("File:")
        to_t = item["to"].removeprefix("File:")
        normalized_map[to_t] = from_t

    metadata: dict[str, dict[str, str]] = {}
    for page in query_data.get("pages", {}).values():
        info = page.get("imageinfo")
        if not info:
            continue
        extra = info[0].get("extmetadata", {})
        canonical_title = page["title"].removeprefix("File:")
        licence = _clean_metadata_text(extra.get("LicenseShortName", {}).get("value", "unknown"))
        licence_url = str(extra.get("LicenseUrl", {}).get("value", "")).strip()
        if not licence_url:
            licence_url = LICENCE_URLS.get(licence, "")
        entry = {
            "url": str(info[0].get("thumburl") or info[0]["url"]),
            "description_url": str(info[0].get("descriptionurl", "")),
            "licence": licence,
            "licence_url": licence_url,
            "author": _clean_metadata_text(extra.get("Artist", {}).get("value", "unknown")),
        }
        metadata[canonical_title] = entry
        if canonical_title in normalized_map:
            metadata[normalized_map[canonical_title]] = entry
    return metadata


def _read_url(url: str, attempts: int = 4) -> bytes:
    """Fetches a URL, retrying with a growing pause on HTTP 429 (rate limit)."""
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data: bytes = response.read()
                return data
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts:
                raise
            pause = 2**attempt
            print(f"    rate-limited, retrying in {pause}s...")
            time.sleep(pause)
    raise RuntimeError("unreachable")


def download_and_shrink(url: str, destination: Path) -> None:
    """
    Downloads an image into a temporary file, validates it with ``imread``,
    downscales to ``MAX_SIZE`` if needed, and atomically replaces ``destination``.
    """
    raw = _read_url(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=destination.suffix, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(raw)

    try:
        image = imread(tmp_path)
        longest = max(image.shape[:2])
        if longest > MAX_SIZE:
            scale = MAX_SIZE / longest
            shape = (max(1, round(image.shape[0] * scale)), max(1, round(image.shape[1] * scale)))
            resized = resize(image, shape, anti_aliasing=True, preserve_range=True)
            uint8_img = np.clip(np.round(resized), 0, 255).astype(np.uint8)
            imsave(str(tmp_path), uint8_img, quality=92)
        tmp_path.replace(destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_attributions(entries: dict[str, dict[str, str]]) -> None:
    """Writes data/ATTRIBUTIONS.md, required by the CC BY / CC BY-SA licences."""
    lines = [
        "# Image credits",
        "",
        "Generated by `generate_test_images.py`. Do not edit by hand.",
        "",
        "## data/ct/",
        "",
        "`brain_axial_*.png` — 10 axial head CT slices from `skimage.data.brain()`,",
        "a subset of the University of North Carolina Volume Rendering Test Data Set.",
        "See the scikit-image documentation for the full provenance.",
        "",
        "## data/synthetic/",
        "",
        "`disc.png` — generated locally by this script. No third-party rights.",
        "",
        "## data/fruits/",
        "",
        f"Photographs from Wikimedia Commons, downscaled to {MAX_SIZE} px on the largest side.",
        "The licences below require attribution (and indication of changes made, here",
        "downscaling); keep this file with the images.",
        "",
        "| File | Source | Author | Licence |",
        "|------|--------|--------|---------|",
    ]
    for local_name, meta in sorted(entries.items()):
        lic = meta["licence"]
        lic_url = meta.get("licence_url") or LICENCE_URLS.get(lic, "")
        lic_cell = f"[{lic}]({lic_url})" if lic_url else lic
        lines.append(
            f"| `{local_name}` | [{meta['title']}]({meta['description_url']}) "
            f"| {meta['author']} | {lic_cell} |"
        )
    lines.append("")
    ATTRIBUTIONS.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Credits written -> {ATTRIBUTIONS}")


def generate_ct() -> None:
    print("=== Head CT (skimage.data.brain) ===")
    ROOT_CT.mkdir(parents=True, exist_ok=True)
    for i, slice_ in enumerate(skdata.brain()):
        out = ROOT_CT / f"brain_axial_{i:02d}.png"
        imsave(str(out), slice_, check_contrast=False)
        print(f"  {out.name}  {slice_.shape}  OK")


def generate_synthetic() -> None:
    """A disc on a flat background: an exact circular contour to check against."""
    print("\n=== Synthetic (offline) ===")
    ROOT_SYNTHETIC.mkdir(parents=True, exist_ok=True)
    size = 256
    image = np.full((size, size), 240, dtype=np.uint8)
    rows, cols = np.ogrid[:size, :size]
    disc = (rows - size // 2) ** 2 + (cols - size // 2) ** 2 < 90**2
    image[disc] = 60
    out = ROOT_SYNTHETIC / "disc.png"
    imsave(str(out), image, check_contrast=False)
    print(f"  {out.name}  {image.shape}  OK")


def generate_fruits() -> None:
    print("\n=== Fruits (Wikimedia Commons) ===")
    ROOT_FRUITS.mkdir(parents=True, exist_ok=True)

    try:
        metadata = fetch_commons_metadata(list(FRUIT_FILES.values()))
    except Exception as exc:
        print(f"  Commons API unreachable ({exc}). Skipping the downloads.")
        print("  The images already in data/fruits/ are left untouched.")
        return

    entries: dict[str, dict[str, str]] = {}
    missing_credit = False
    for local_name, title in FRUIT_FILES.items():
        meta = metadata.get(title)
        if meta is None:
            print(f"  {local_name}  SKIPPED (no such file on Commons: {title})")
            if (ROOT_FRUITS / local_name).exists():
                missing_credit = True
            continue
        try:
            download_and_shrink(meta["url"], ROOT_FRUITS / local_name)
        except Exception as exc:
            print(f"  {local_name}  FAILED ({exc})")
            if (ROOT_FRUITS / local_name).exists():
                entries[local_name] = {**meta, "title": title}
            continue
        size_kb = (ROOT_FRUITS / local_name).stat().st_size // 1024
        print(f"  {local_name}  {size_kb} KB  {meta['licence']}  OK")
        entries[local_name] = {**meta, "title": title}
        time.sleep(1)  # stay well under the Commons rate limit

    if entries and not missing_credit:
        write_attributions(entries)
    elif missing_credit:
        print("  Keeping existing ATTRIBUTIONS.md to avoid dropping credits for skipped files.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip the Wikimedia downloads (CT slices still require a local pooch cache).",
    )
    args = parser.parse_args()

    try:
        generate_ct()
    except Exception as exc:
        if args.offline:
            print(f"  CT slices unavailable offline without local pooch cache ({exc}).")
        else:
            raise
    generate_synthetic()
    if args.offline:
        print("\n=== Fruits skipped (--offline) ===")
    else:
        generate_fruits()

    print("\nDone.")


if __name__ == "__main__":
    main()
