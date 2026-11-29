"""Portable asset identities and strict PlantDoc annotation parsing."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plantdisease.data.labels import Mapping
from plantdisease.errors import DataError

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Asset:
    """Source image; its origin is immutable and inherited by every object."""

    source_id: str
    path: str
    origin: str
    pv_label: str = ""


def sha256_file(path: Path) -> str:
    """Hash exact input bytes without modifying the file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_assets(root: Path, classes: list[str]) -> list[Asset]:
    """Find color-only PV and official PD sources; reject unsupported files and links."""
    pv = root / "plantvillage/color"
    required = [
        pv,
        root / "plantdoc/train/img",
        root / "plantdoc/train/ann",
        root / "plantdoc/test/img",
    ]
    for folder in required:
        if not folder.is_dir():
            raise DataError(
                f"Required folder missing: {folder}. Fix dataset layout/configuration."
            )
    folders = sorted(p.name for p in pv.iterdir() if p.is_dir())
    if folders != classes:
        raise DataError("PlantVillage color class folders disagree with label_map v1.")
    assets: list[Asset] = []
    roots = [
        (pv, "pv"),
        (root / "plantdoc/train/img", "pd_train"),
        (root / "plantdoc/test/img", "pd_test"),
    ]
    for folder, origin in roots:
        images = sorted(p for p in folder.rglob("*") if p.is_file())
        if not images:
            raise DataError(f"Image folder is empty: {folder}")
        for p in images:
            if p.suffix.lower() not in EXTENSIONS:
                raise DataError(f"Unexpected file in image tree: {p}. Review it explicitly.")
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                raise DataError(f"Image link escapes or aliases the dataset: {p}")
            relative = p.relative_to(root).as_posix()
            sid = hashlib.sha256(f"{origin}:{relative}".encode()).hexdigest()[:24]
            if origin == "pv" and len(p.relative_to(pv).parts) != 2:
                raise DataError(f"Expected color/<class>/<image>, found: {p}")
            assets.append(Asset(sid, relative, origin, p.parent.name if origin == "pv" else ""))
    return assets


def read_annotations(
    root: Path, assets: list[Asset], mappings: dict[str, Mapping], *, split: str = "train"
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Read annotation metadata only; default preparation accepts official train only."""
    if split not in {"train", "test"}:
        raise DataError("PlantDoc annotation split must be train or test.")
    by_path = {a.path: a for a in assets if a.origin == f"pd_{split}"}
    folder = root / f"plantdoc/{split}/ann"
    if not folder.is_dir():
        raise DataError(f"Annotation folder missing: {folder}")
    objects: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    seen: set[str] = set()
    for annotation in sorted(folder.glob("*.json")):
        if annotation.is_symlink():
            raise DataError(f"Annotation symlinks are not accepted: {annotation}")
        relative = annotation.relative_to(root).as_posix()
        image_path = f"plantdoc/{split}/img/{annotation.name[:-5]}"
        if image_path not in by_path:
            raise DataError(f"Annotation has no corresponding image: {relative}")
        seen.add(image_path)
        raw_bytes = annotation.read_bytes()
        hashes[relative] = hashlib.sha256(raw_bytes).hexdigest()
        try:
            data = json.loads(raw_bytes)
            width, height = data["size"]["width"], data["size"]["height"]
            entries = data["objects"]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise DataError(
                f"Malformed annotation: {relative}. Restore/review the JSON."
            ) from exc
        if (
            type(width) is not int
            or type(height) is not int
            or min(width, height) <= 0
            or not isinstance(entries, list)
            or not entries
        ):
            raise DataError(f"Invalid dimensions or empty objects list: {relative}")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise DataError(f"Object {index} is not a mapping: {relative}")
            label = entry.get("classTitle")
            if label not in mappings:
                raise DataError(
                    f"Unmapped class {label!r} in {relative}. Update the explicit map."
                )
            point_data = entry.get("points")
            points = point_data.get("exterior", []) if isinstance(point_data, dict) else []
            if (
                entry.get("geometryType") != "rectangle"
                or not isinstance(points, list)
                or len(points) != 2
                or any(not isinstance(p, list) or len(p) != 2 for p in points)
            ):
                raise DataError(
                    f"Expected rectangle with two corners: {relative}, object {index}"
                )
            values = [v for point in points for v in point]
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise DataError(f"Nonfinite/nonnumeric box: {relative}, object {index}")
            left, top, right, bottom = values
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise DataError(f"Empty/out-of-bounds box: {relative}, object {index}")
            mapping = mappings[label]
            asset = by_path[image_path]
            objects.append(
                {
                    "object_id": f"{asset.source_id}:{index}",
                    "source_id": asset.source_id,
                    "image_path": image_path,
                    "annotation_path": relative,
                    "object_index": index,
                    "original_label": label,
                    "mapped_label": mapping.mapped_label,
                    "status": mapping.status,
                    "target_index": mapping.target_index,
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "width": width,
                    "height": height,
                    "origin": asset.origin,
                    "annotation_sha256": hashes[relative],
                }
            )
    missing = sorted(set(by_path) - seen)
    if missing:
        raise DataError(f"Images without annotations ({len(missing)}): {missing[:3]}")
    return objects, hashes
