"""Versioned label semantics and independent policy switches."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plantdisease.errors import DataError


@dataclass(frozen=True)
class Mapping:
    """Original annotation title, shared class and mapping uncertainty."""

    original_label: str
    mapped_label: str
    status: str
    target_index: int


def load_labels(path: Path) -> tuple[list[str], dict[str, Mapping]]:
    """Validate canonical class order and a one-to-one explicit crosswalk."""
    if not path.is_file():
        raise DataError(f"Label map missing: {path}. Restore configs/label_map_v1.json.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise DataError("Expected label_map version 1.")
    classes = data.get("shared_classes")
    if (
        not isinstance(classes, list)
        or not classes
        or any(not isinstance(c, str) for c in classes)
        or sorted(set(classes)) != classes
    ):
        raise DataError("shared_classes must be nonempty, unique, sorted class strings.")
    mappings: dict[str, Mapping] = {}
    targets: set[str] = set()
    entries = data.get("plantdoc_mappings")
    if not isinstance(entries, list):
        raise DataError("plantdoc_mappings must be a list of explicit rows.")
    for row in entries:
        if not isinstance(row, dict):
            raise DataError("Every mapping row must be a JSON object.")
        original, target, status = (
            row.get(k) for k in ("original_label", "mapped_label", "status")
        )
        if (
            not isinstance(original, str)
            or not isinstance(target, str)
            or not isinstance(status, str)
            or target not in classes
            or status not in {"D", "H?", "S?"}
            or original in mappings
            or target in targets
        ):
            raise DataError(f"Invalid, repeated, or unmapped label-map row: {row}")
        mappings[original] = Mapping(original, target, status, classes.index(target))
        targets.add(target)
    if not mappings:
        raise DataError("plantdoc_mappings must contain explicit mapping rows.")
    return classes, mappings


def label_enabled(status: str, policy: dict[str, Any]) -> bool:
    """Filter H? and S? independently without altering stored labels or source roles."""
    return not (
        (status == "H?" and policy["exclude_hypothesis_healthy"])
        or (status == "S?" and policy["exclude_hypothesis_specificity"])
    )
