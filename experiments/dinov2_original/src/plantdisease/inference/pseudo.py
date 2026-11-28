"""Default-off unlabeled proposal CSVs; no automatic training-manifest mutation."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from plantdisease.data.images import read_rgb
from plantdisease.data.records import EXTENSIONS, sha256_file
from plantdisease.errors import DataError
from plantdisease.inference.predict import Predictor
from plantdisease.reporting import write_csv


def validate_input(row: dict[str, str], root: Path, protected: list[dict[str, str]]) -> Path:
    path = Path(row["path"])
    resolved = path.resolve()
    if (
        row.get("role") != "unlabeled"
        or row.get("origin") != "unlabeled"
        or path.is_symlink()
        or not resolved.is_relative_to(root.resolve())
        or {
            "test",
            "val",
            "validation",
            "test_locked",
            "locked",
            "my_field_test",
            "official_test",
        }
        & {part.lower() for part in resolved.parts}
    ):
        raise DataError("Pseudo-labeling refuses locked/test/val or non-unlabeled inputs.")
    digest = sha256_file(path)
    image = read_rgb(path)[0]
    pixel = hashlib.sha256(
        f"RGB:{image.width}x{image.height}:".encode() + image.tobytes()
    ).hexdigest()
    if any(digest == r.get("sha256") or pixel == r.get("pixel_sha256") for r in protected):
        raise DataError("Pseudo input duplicates a frozen labeled/locked source.")
    return resolved


def pseudo_labels(
    predictor: Predictor,
    root: Path,
    output: Path,
    protected: list[dict[str, str]],
    *,
    enabled: bool = False,
    confidence: float = 0.95,
    per_class_cap: int = 100,
    checkpoint_sha256: str = "",
    calibration_sha256: str = "",
) -> dict[str, Any]:
    if not root.is_dir():
        return {"status": "SKIPPED", "reason": f"No unlabeled folder: {root}"}
    if not enabled:
        return {"status": "DISABLED", "reason": "Pseudo-labeling is default-off."}
    if not 0 <= confidence <= 1 or type(per_class_cap) is not int or per_class_cap < 1:
        raise DataError("Invalid pseudo confidence/cap.")
    if not checkpoint_sha256 or not calibration_sha256:
        raise DataError("Pseudo-label provenance requires checkpoint and calibration hashes.")
    paths = sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())
    for p in paths:
        if p.suffix.lower() not in EXTENSIONS:
            raise DataError(f"Unexpected unlabeled asset: {p.name}")
    # Validate the entire collection before any prediction or output is produced.
    paths = [
        validate_input(
            {"path": str(p), "role": "unlabeled", "origin": "unlabeled"}, root, protected
        )
        for p in paths
    ]
    candidates: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        top = predictor.predict(path)[0]["top3"][0]
        if top["probability"] >= confidence:
            candidates[top["class_id"]].append(
                {
                    "path": path.relative_to(root.resolve()).as_posix(),
                    "role": "pseudo_train",
                    "original_label": "",
                    "mapped_label": top["label"],
                    "status": "pseudo",
                    "target_index": top["class_id"],
                    "confidence": top["probability"],
                    "source_sha256": sha256_file(path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "calibration_sha256": calibration_sha256,
                    "threshold": confidence,
                    "provenance": "unlabeled inference; not a verified diagnosis",
                }
            )
    selected = [
        r
        for cls in sorted(candidates)
        for r in sorted(candidates[cls], key=lambda r: (-r["confidence"], r["path"]))[
            :per_class_cap
        ]
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, selected)
    result = {
        "status": "PROPOSALS_ONLY",
        "candidates": sum(map(len, candidates.values())),
        "selected": len(selected),
        "per_class_cap": per_class_cap,
        "by_class": {str(k): min(len(v), per_class_cap) for k, v in candidates.items()},
        "training_manifests_modified": False,
    }
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result
