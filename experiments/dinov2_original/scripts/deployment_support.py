"""Read-only local adapter for the original Colab bundle and CPU deployment API."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from plantdisease.data.cache import FrozenRelease
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.inference.bundle import RunBundle
from plantdisease.stage_b import find_crop_cache
from plantdisease.stage_b_config import Settings, load_settings
from plantdisease.training.checkpoint import read_checkpoint
from plantdisease.training.config import config_hash
from plantdisease.training.model import build_model

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "plantdisease"
OUTPUT = ROOT / "reports/final_model"
RUN = PROJECT / "experiments/colab_results/colab_v2_field_mix_s42"
CHECKPOINT = RUN / "best.pt"
EXPECTED_SHA = "103a8c25fb5f062340bef0f46140ddb5984d9b873daafcd7a08b55c5857ac2c1"


def new_json(path: Path, value: Any) -> None:
    """Never replace a file that existed before this call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_identity() -> dict[str, Any]:
    """Verify metadata and checkpoint before constructing a model or loading pixels."""
    digest = sha256_file(CHECKPOINT)
    if digest != EXPECTED_SHA:
        raise DataError("Selected checkpoint SHA-256 differs from the frozen candidate.")
    raw = json.loads((RUN / "config.json").read_text())
    context = json.loads((RUN / "data_config.json").read_text())
    labels = json.loads((RUN / "label_map.json").read_text())
    summary = json.loads((RUN / "summary.json").read_text())
    release = PROJECT / context["settings"]["paths"]["frozen_release"]
    if not release.resolve().is_relative_to(PROJECT.resolve()):
        raise DataError("Frozen release escapes project.")
    config_digest = config_hash(raw, context)
    if summary["config_hash"] != config_digest:
        raise DataError("Saved configuration/data hash differs from summary.")
    expected_labels = json.loads((PROJECT / "configs/label_map_v1.json").read_text())
    if labels != context["label_map"] or labels != expected_labels:
        raise DataError("Saved and local ordered label maps differ.")
    if len(labels["shared_classes"]) != 38 or len(set(labels["shared_classes"])) != 38:
        raise DataError("Exactly 38 distinct ordered classes required.")
    release_digest = sha256_file(release / "release_hashes.json")
    if release_digest != context["frozen_release_sha256"]:
        raise DataError("Frozen release manifest hash differs.")
    hashes = json.loads((release / "release_hashes.json").read_text())
    checked: dict[str, str] = {}
    for name, expected in hashes.items():
        if Path(name).name != name:
            raise DataError("Frozen release member must be a basename.")
        if name.lower().startswith("test") or "official_test" in name.lower():
            raise DataError("Unexpected official-test member in development release.")
        actual = sha256_file(release / name)
        if actual != expected:
            raise DataError(f"Frozen member changed: {name}")
        checked[name] = actual
    if labels != json.loads((release / "label_map.json").read_text()):
        raise DataError("Frozen label map differs.")
    if (
        raw["run"]["preset"] != "field_mix"
        or raw["run"]["seed"] != 42
        or raw["training"]["grad_scaler_init_scale"] != 1.0
        or raw["training"]["lp_epochs"] != 3
        or raw["training"]["ft_epochs"] != 12
        or context["official_test_used"] is not False
        or context["settings"]["compositing"]["enabled"] is not False
    ):
        raise DataError("Selected run identity differs from approved field_mix run.")
    return {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": digest,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "config_hash": config_digest,
        "frozen_release_sha256": release_digest,
        "crop_receipt_sha256": context["crop_receipt_sha256"],
        "label_map_sha256": sha256_file(RUN / "label_map.json"),
        "config_file_sha256": sha256_file(RUN / "config.json"),
        "data_config_file_sha256": sha256_file(RUN / "data_config.json"),
        "release_members": checked,
        "official_test_used": False,
        "config_preserved": True,
        "device": "cpu",
    }


class LocalBundle(RunBundle):
    """Use existing RunBundle methods with explicitly relocated filesystem paths.

    Original config/context remain unchanged; only Settings path values are local.
    This avoids adding the absent Colab YAML to the original project's configs.
    """

    def __init__(self, dataset_root: Path | None = None):
        identity = verify_identity()
        self.project, self.checkpoint, self.directory = PROJECT, CHECKPOINT, RUN
        self.raw = json.loads((RUN / "config.json").read_text())
        self.context = json.loads((RUN / "data_config.json").read_text())
        self.digest = identity["checkpoint_sha256"]
        local = load_settings(PROJECT / "configs/stage_b.yaml")
        settings = copy.deepcopy(self.context["settings"])
        settings["paths"] = {
            **settings["paths"],
            "dataset_root": str(dataset_root.resolve() if dataset_root else local.dataset),
            "frozen_release": str(local.release),
            "release_reference": str(local.reference),
            "label_map": str(local.label_map),
            "output_root": str(local.output),
        }
        self.cfg = Settings(
            PROJECT,
            dataset_root.resolve() if dataset_root else local.dataset,
            local.release,
            local.reference,
            local.label_map,
            local.output,
            settings,
        )
        for key, value in self.context["settings"].items():
            if key != "paths" and self.cfg.raw[key] != value:
                raise DataError(f"Non-path setting changed: {key}")
        self.release = FrozenRelease(self.cfg)
        self.cache = find_crop_cache(self.cfg, self.release)
        if sha256_file(self.cache / "receipt.json") != self.context["crop_receipt_sha256"]:
            raise DataError("Crop cache receipt differs from selected run.")
        state = read_checkpoint(CHECKPOINT)
        if state["config_hash"] != identity["config_hash"]:
            raise DataError("Checkpoint configuration/data identity differs.")
        self.model = (
            build_model(
                self.raw["model"],
                PROJECT / self.raw["paths"]["model_cache"],
                tiny=False,
                resume=True,
            )
            .cpu()
            .float()
            .eval()
        )
        self.model.load_state_dict(state["model"], strict=True)
        self.model.requires_grad_(False)
        # Calibration needs scalar provenance, never optimizer/RNG state restoration.
        self.state = {key: state[key] for key in ["config_hash", "epoch", "precision"]}
        self.identity = identity


def ordered_ids_digest(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
