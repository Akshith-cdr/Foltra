"""Read a frozen Stage A release and apply label policies without resplitting."""

import csv
import json
from pathlib import Path

from plantdisease.config import Config
from plantdisease.data.labels import label_enabled
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError


def read_development_manifest(cfg: Config, role: str) -> list[dict[str, str]]:
    """Verify report integrity and filter fixed source roles; never open raw/test images."""
    if role not in {"train", "val"}:
        raise DataError("Development manifest role must be train or val.")
    hashes_path = cfg.output / "release_hashes.json"
    if not hashes_path.is_file() or (cfg.output / "FAILED.json").exists():
        raise DataError(
            "No complete frozen release. Run prepare once with a fresh output_root."
        )
    hashes = json.loads(hashes_path.read_text())
    if not isinstance(hashes, dict):
        raise DataError("Malformed release hashes; restore the frozen release.")
    for name, digest in hashes.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not isinstance(digest, str)
            or sha256_file(cfg.output / name) != digest
        ):
            raise DataError(
                f"Frozen release integrity failure: {name}. Do not edit its manifests."
            )
    rows = []
    with (cfg.output / "objects_all.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["role"] != role:
                continue
            if row["origin"] not in {"pd_train", "pv"} or row["label_map_version"] != "1":
                raise DataError("Locked or unsupported row reached the development manifest.")
            if label_enabled(row["status"], cfg.section("labels")):
                rows.append(row)
    return rows
