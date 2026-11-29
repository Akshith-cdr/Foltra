"""EXIF-aware image reading, geometry and deterministic CPU fingerprints."""

import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps, UnidentifiedImageError

from plantdisease.data.records import Asset, sha256_file
from plantdisease.errors import DataError

Array = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class Fingerprint:
    """Exact and perceptual evidence; hashes describe this implementation's convention."""

    asset: Asset
    sha256: str
    pixel_sha256: str
    width: int
    height: int
    orientation: int
    phashes: tuple[int, ...]
    dhash: int


def read_rgb(path: Path) -> tuple[Image.Image, int]:
    """Decode and orient once; copy RGB pixels out of the closed input handle."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as source:
                source.load()
                orientation = int(source.getexif().get(274, 1))
                return ImageOps.exif_transpose(source).convert("RGB"), orientation
    except (
        OSError,
        ValueError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise DataError(
            f"Cannot safely decode {path}: {exc}. Review/restore this source."
        ) from exc


def crop_box(row: dict[str, Any], margin: float) -> tuple[int, int, int, int]:
    """Expand each side by a fraction of its box dimension, round outward and clip."""
    import math

    x1, y1, x2, y2 = (float(row[k]) for k in ("left", "top", "right", "bottom"))
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return (
        max(0, math.floor(x1 - dx)),
        max(0, math.floor(y1 - dy)),
        min(int(row["width"]), math.ceil(x2 + dx)),
        min(int(row["height"]), math.ceil(y2 + dy)),
    )


def variants(image: Array) -> list[Array]:
    """Identity, three quarter turns, then their mirrors, in a frozen order."""
    return [
        np.ascontiguousarray(np.rot90(base, k))
        for base in (image, np.fliplr(image))
        for k in range(4)
    ]


def bits_to_int(bits: npt.NDArray[np.bool_]) -> int:
    """Pack deterministic Boolean hash bits into a Python integer."""
    return int.from_bytes(np.packbits(bits.ravel()).tobytes(), "big")


def phash(image: Array) -> int:
    """64-bit DCT hash; exclude the DC term when selecting the median threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = np.asarray(cv2.dct(small), dtype=np.float32)[:8, :8].ravel()
    return bits_to_int(coefficients > np.median(coefficients[1:]))


def fingerprint(
    root: Path,
    asset: Asset,
    inspect: Callable[[Image.Image], None] | None = None,
) -> tuple[Fingerprint, Array]:
    """Hash original bytes and EXIF-oriented RGB; return a bounded verification preview."""
    path = root / asset.path
    before = path.stat()
    byte_hash = sha256_file(path)
    image, orientation = read_rgb(path)
    pixel = hashlib.sha256()
    pixel.update(f"RGB:{image.width}x{image.height}:".encode())
    pixel.update(image.tobytes())
    preview_image = image.copy()
    preview_image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    preview = np.asarray(preview_image).copy()
    # Rotate the small DCT input, rather than resizing the full image eight times.
    thumb = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS))
    hashes = tuple(phash(v) for v in variants(thumb))
    gray = cv2.cvtColor(np.asarray(image.resize((9, 8))), cv2.COLOR_RGB2GRAY)
    d_hash = bits_to_int(gray[:, 1:] > gray[:, :-1])
    if inspect is not None:
        inspect(image)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise DataError(
            f"Input changed while being inspected: {asset.path}. Retry after freezing it."
        )
    return Fingerprint(
        asset,
        byte_hash,
        pixel.hexdigest(),
        image.width,
        image.height,
        orientation,
        hashes,
        d_hash,
    ), preview
