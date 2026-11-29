"""One explicit, read-only data preparation and locked-test overlap screen."""

import csv
import importlib.metadata
import json
import platform
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image

from plantdisease.config import Config
from plantdisease.data.backgrounds import background_regions
from plantdisease.data.dedupe import group_duplicates
from plantdisease.data.images import Array, fingerprint, read_rgb
from plantdisease.data.labels import label_enabled, load_labels
from plantdisease.data.records import Asset, collect_assets, read_annotations, sha256_file
from plantdisease.data.review import review_crops
from plantdisease.data.splits import split_groups
from plantdisease.errors import DataError
from plantdisease.reporting import class_counts, totals, write_csv, write_json


def inspect_data(cfg: Config) -> dict[str, Any]:
    """Count source files and annotation metadata; do not decode test pixels."""
    classes, mappings = load_labels(cfg.label_map)
    assets = collect_assets(cfg.dataset, classes)
    train, _ = read_annotations(cfg.dataset, assets, mappings)
    test, _ = read_annotations(cfg.dataset, assets, mappings, split="test")
    rows = [{**row, "role": row["origin"]} for row in train + test]
    return {
        "images_by_origin": dict(Counter(a.origin for a in assets)),
        "plantdoc_objects_by_split": {"train": len(train), "test": len(test)},
        "plantdoc_classes": class_counts(rows),
        "plantvillage_classes": dict(Counter(a.pv_label for a in assets if a.origin == "pv")),
        "my_field_test": private_status(cfg, classes),
    }


def private_status(cfg: Config, classes: list[str]) -> dict[str, Any]:
    """Inspect the optional locked folder layout without opening its photos."""
    if not cfg.private_test.exists():
        return {
            "status": "SKIPPED",
            "message": "my_field_test absent; optional evaluation skipped.",
        }
    if not cfg.private_test.is_dir():
        raise DataError("my_field_test must be a directory of <shared_class_name>/*.jpg.")
    count = 0
    for folder in sorted(cfg.private_test.iterdir()):
        if not folder.is_dir() or folder.name not in classes:
            raise DataError(f"Invalid private-test class folder: {folder.name}")
        for path in folder.iterdir():
            if not path.is_file() or path.suffix.lower() != ".jpg" or path.is_symlink():
                raise DataError(
                    "my_field_test requires <shared_class_name>/*.jpg regular files."
                )
            count += 1
    return {
        "status": "PRESENT_LOCKED",
        "images": count,
        "message": "Whole-leaf photos; pixels/labels reserved for final evaluation.",
    }


def prepare(cfg: Config) -> dict[str, Any]:
    """Prepare a fresh manifest release; never overwrite or modify a dataset."""
    if cfg.output.exists():
        raise DataError(
            f"Output already exists: {cfg.output}. Choose a fresh output_root; "
            "Reuse frozen manifests for later stages; do not rescreen test."
        )
    classes, mappings = load_labels(cfg.label_map)
    assets = collect_assets(cfg.dataset, classes)
    objects, annotation_hashes = read_annotations(cfg.dataset, assets, mappings)
    private = private_status(cfg, classes)
    cfg.output.mkdir(parents=True, exist_ok=False)
    write_json(cfg.output / "config.json", cfg.raw)
    write_json(cfg.output / "label_map.json", json.loads(cfg.label_map.read_text()))
    try:
        return _prepare(cfg, assets, objects, annotation_hashes, classes, private)
    except (DataError, OSError) as exc:
        write_json(
            cfg.output / "FAILED.json",
            {
                "status": "FAILED_NO_RELEASE",
                "error": str(exc),
                "action": "Keep inputs unchanged; review findings; choose a fresh output_root.",
            },
        )
        raise


def _prepare(
    cfg: Config,
    assets: list[Asset],
    objects: list[dict[str, Any]],
    annotation_hashes: dict[str, str],
    classes: list[str],
    private: dict[str, Any],
) -> dict[str, Any]:
    cv2.setNumThreads(1)
    cv2.setRNGSeed(int(cfg.raw["seed"]))
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in objects:
        by_source[row["source_id"]].append(row)
    before = {
        a.source_id: (
            (cfg.dataset / a.path).stat().st_size,
            (cfg.dataset / a.path).stat().st_mtime_ns,
        )
        for a in assets
    }
    fingerprints = []
    suspicious: list[dict[str, Any]] = []
    locked_previews: dict[str, Array] = {}
    decode_failures: list[dict[str, Any]] = []
    for i, asset in enumerate(assets):

        def inspect(image: Image.Image, source_id: str = asset.source_id) -> None:
            suspicious.extend(
                review_crops(
                    image,
                    by_source[source_id],
                    cfg.section("review"),
                    cfg.section("crop")["margin"],
                )
            )

        try:
            fp, small = fingerprint(
                cfg.dataset, asset, inspect if asset.origin == "pd_train" else None
            )
        except DataError as exc:
            decode_failures.append(
                {"source_id": asset.source_id, "image_path": asset.path, "error": str(exc)}
            )
            continue
        fingerprints.append(fp)
        if asset.origin == "pd_test":
            locked_previews[asset.source_id] = small
        if (i + 1) % 2000 == 0:
            print(f"Fingerprint/readability {i + 1}/{len(assets)}", flush=True)
    write_csv(
        cfg.output / "decode_failures.csv",
        decode_failures,
        ["source_id", "image_path", "error"],
    )
    if decode_failures:
        raise DataError(
            f"{len(decode_failures)} unreadable/misaligned inputs. "
            "See decode_failures.csv; no split was released and nothing was deleted."
        )
    by_id = {a.source_id: a for a in assets}

    @lru_cache(maxsize=64)
    def preview(source: str) -> Array:
        if source in locked_previews:
            return locked_previews[source]
        image, _ = read_rgb(cfg.dataset / by_id[source].path)
        image.thumbnail((640, 640))
        return np.asarray(image).copy()

    fields = [
        "left",
        "right",
        "left_path",
        "right_path",
        "left_origin",
        "right_origin",
        "kind",
        "accepted",
        "evidence",
    ]
    with (cfg.output / "duplicate_edges.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def emit(edge: dict[str, Any]) -> None:
            left, right = by_id[edge["left"]], by_id[edge["right"]]
            writer.writerow(
                {
                    **edge,
                    "left_path": left.path,
                    "right_path": right.path,
                    "left_origin": left.origin,
                    "right_origin": right.origin,
                    "evidence": json.dumps(edge["evidence"], sort_keys=True),
                }
            )

        groups, excluded, duplicate_counts = group_duplicates(
            fingerprints,
            preview,
            cfg.section("duplicates"),
            emit,
            lambda message: print(message, flush=True),
        )
    write_json(
        cfg.output / "screen_evidence.json",
        {
            "groups": groups,
            "excluded": sorted(excluded),
            "counts": duplicate_counts,
            "fingerprints": [asdict(fp) for fp in fingerprints],
            "note": "Persisted before splitting; test labels/predictions were not read.",
        },
    )
    roles, coverage = split_groups(
        assets, objects, groups, excluded, cfg.raw["seed"], cfg.section("split")
    )
    fp_by_id = {f.asset.source_id: f for f in fingerprints}
    source_rows = []
    for asset in assets:
        fp = fp_by_id[asset.source_id]
        source_rows.append(
            {
                **asdict(asset),
                "group_id": groups[asset.source_id],
                "role": roles[asset.source_id],
                "sha256": fp.sha256,
                "pixel_sha256": fp.pixel_sha256,
                "width": fp.width,
                "height": fp.height,
                "exif_orientation": fp.orientation,
                "phash_variants": ";".join(f"{h:016x}" for h in fp.phashes),
                "dhash": f"{fp.dhash:016x}",
            }
        )
    all_objects = objects.copy()
    for asset in assets:
        if asset.origin == "pv":
            fp = fp_by_id[asset.source_id]
            all_objects.append(
                {
                    "object_id": f"{asset.source_id}:whole",
                    "source_id": asset.source_id,
                    "image_path": asset.path,
                    "annotation_path": "",
                    "object_index": 0,
                    "original_label": asset.pv_label,
                    "mapped_label": asset.pv_label,
                    "status": "PV",
                    "target_index": classes.index(asset.pv_label),
                    "left": 0,
                    "top": 0,
                    "right": fp.width,
                    "bottom": fp.height,
                    "width": fp.width,
                    "height": fp.height,
                    "origin": "pv",
                    "annotation_sha256": "",
                }
            )
    for row in all_objects:
        sid = row["source_id"]
        row.update(
            role=roles[sid],
            group_id=groups[sid],
            image_sha256=fp_by_id[sid].sha256,
            label_map_version=1,
            included_by_label_policy=label_enabled(row["status"], cfg.section("labels")),
        )
    development = [r for r in all_objects if r["role"] in {"train", "val"}]
    if any(r["origin"] not in {"pd_train", "pv"} for r in development):
        raise DataError("Locked origin reached development manifest.")
    train_groups = {r["group_id"] for r in development if r["role"] == "train"}
    val_groups = {r["group_id"] for r in development if r["role"] == "val"}
    locked_groups = {groups[a.source_id] for a in assets if a.origin == "pd_test"}
    if train_groups & val_groups or (train_groups | val_groups) & locked_groups:
        raise DataError("Duplicate group crosses active or locked roles.")
    for asset in assets:
        stat = (cfg.dataset / asset.path).stat()
        if before[asset.source_id] != (stat.st_size, stat.st_mtime_ns):
            raise DataError(f"Input changed during preparation: {asset.path}")
    if any(
        sha256_file(cfg.dataset / path) != digest for path, digest in annotation_hashes.items()
    ):
        raise DataError("Annotation metadata changed during preparation.")
    review_rows = [
        {**r, "role": roles[r["source_id"]], "group_id": groups[r["source_id"]]}
        for r in suspicious
    ]
    for name, rows in [
        ("sources.csv", source_rows),
        ("objects_all.csv", all_objects),
        (
            "train.csv",
            [r for r in development if r["role"] == "train" and r["included_by_label_policy"]],
        ),
        (
            "val.csv",
            [r for r in development if r["role"] == "val" and r["included_by_label_policy"]],
        ),
        (
            "excluded_test_duplicates.csv",
            [r for r in source_rows if r["role"] == "excluded_test_duplicate"],
        ),
        ("suspicious_crops.csv", review_rows),
        ("class_counts.csv", class_counts(all_objects)),
        ("class_coverage.csv", coverage),
        ("background_regions.csv", background_regions(all_objects)),
    ]:
        write_csv(cfg.output / name, rows)
    write_json(
        cfg.output / "input_hashes.json",
        {
            "images": {a.path: fp_by_id[a.source_id].sha256 for a in assets},
            "annotations": annotation_hashes,
            "label_map_sha256": sha256_file(cfg.label_map),
        },
    )
    write_json(
        cfg.output / "split_manifest.json",
        {
            "schema_version": 1,
            "seed": cfg.raw["seed"],
            "label_map_version": 1,
            "validation_fraction": cfg.section("split")["validation_fraction"],
            "sources": {
                sid: {"role": roles[sid], "group_id": groups[sid]} for sid in sorted(roles)
            },
            "test_labels_read": False,
            "test_predictions_used": False,
            "test_screen": "one pixel-only preparation screen; reuse frozen release",
        },
    )
    write_json(
        cfg.output / "code_hashes.json",
        {
            p.relative_to(cfg.project).as_posix(): sha256_file(p)
            for folder in ["src", "configs", "scripts"]
            for p in sorted((cfg.project / folder).rglob("*"))
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix in {".py", ".yaml", ".json"}
        },
    )
    summary = {
        "schema_version": 1,
        "status": "PREPARED_DEVELOPMENT_ONLY",
        "label_map_version": 1,
        "input_images": dict(Counter(a.origin for a in assets)),
        "original_pd_train_objects": len(objects),
        "totals": totals(all_objects),
        "duplicate_evidence": duplicate_counts,
        "excluded_sources": dict(Counter(by_id[sid].origin for sid in excluded)),
        "suspicious_objects": len(suspicious),
        "review_flags": dict(
            Counter(flag for r in suspicious for flag in r["review_flags"].split(";"))
        ),
        "exif_orientations": dict(
            Counter(str(fp.orientation) for fp in fingerprints if fp.asset.origin == "pd_train")
        ),
        "my_field_test": private,
        "calibration_role": "same val as model selection",
        "background_source": "PD train strips outside boxes; optional backgrounds/",
        "environment": {
            "python": platform.python_version(),
            "device": "CPU",
            **{
                p: importlib.metadata.version(p)
                for p in ["numpy", "Pillow", "PyYAML", "opencv-python-headless"]
            },
        },
        "limitations": [
            "Near retrieval: 64-bit pHash radius with eight rotation/mirror variants; "
            "close pixels or ORB/RANSAC verifies candidates. Arbitrary crops can be missed.",
            "Accepted near matches are algorithmic decisions, not biological identity proof. "
            "Rejected candidates and all thresholds are retained.",
            "Fruit/text review flags are unconfirmed heuristics; no OCR/organ detector is run. "
            "False positives/negatives are expected; suspicious crops stay in their roles.",
            "Test labels/predictions are not read by prepare; only authorized test pixels "
            "supply duplicate exclusion evidence.",
            "Validation is shared by selection/calibration; fitted ECE is optimistic.",
            "No training, model download, GPU path, or field accuracy was tested in Stage A.",
        ],
    }
    write_json(cfg.output / "summary.json", summary)
    (cfg.output / "report.md").write_text(
        "# Stage A data preparation\n\n"
        + "Status: PREPARED_DEVELOPMENT_ONLY. Raw inputs were not written.\n\n"
        + "## Counts\n\n~~~json\n"
        + json.dumps(summary, indent=2)
        + "\n~~~\n\n"
        + "Review duplicate_edges.csv, excluded_test_duplicates.csv, suspicious_crops.csv "
        + "and class_coverage.csv. No suspicious crop was deleted or relabeled. "
        + "Test-connected exclusions are source/component-wide.\n",
        encoding="utf-8",
    )
    write_json(
        cfg.output / "release_hashes.json",
        {p.name: sha256_file(p) for p in sorted(cfg.output.iterdir()) if p.is_file()},
    )
    return summary
