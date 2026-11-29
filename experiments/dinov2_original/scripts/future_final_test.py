"""Frozen future entry point. DOCUMENTED ONLY: not executed during finalization."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from deployment_support import CHECKPOINT, OUTPUT, LocalBundle
from plantdisease.data.records import sha256_file
from plantdisease.inference.final_test import official_factory, one_shot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    freeze = json.loads((OUTPUT / "freeze.json").read_text())
    calibration = OUTPUT / "calibration/calibration.json"
    if sha256_file(CHECKPOINT) != freeze["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed.")
    if sha256_file(calibration) != freeze["calibration_json_sha256"]:
        raise ValueError("Frozen calibration changed.")
    torch.set_num_threads(2)
    bundle = LocalBundle(dataset_root=args.dataset_root)
    bundle.predictor(calibration)
    result = one_shot(
        OUTPUT / "official_test_uses",
        "colab_v2_field_mix_s42_deployment_frozen",
        CHECKPOINT,
        official_factory(bundle),  # Evaluated before one_shot claims any use.
        json.loads(calibration.read_text()),
        bundle.release.classes,
        resamples=2000,
        seed=42,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
