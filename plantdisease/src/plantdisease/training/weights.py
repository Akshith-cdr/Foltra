"""Separate explicit pretrained download/224-forward probe; never silently skip."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from plantdisease.data.records import sha256_file
from plantdisease.reporting import write_json
from plantdisease.training.config import load_config
from plantdisease.training.model import build_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage_c.yaml"))
    args = parser.parse_args()
    project, raw = load_config(args.config)
    cache = project / raw["paths"]["model_cache"]
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    torch.set_num_threads(2)
    result = {
        "requested_model": raw["model"]["name"],
        "pretrained": True,
        "input_size": 224,
        "device": "cpu",
    }
    try:
        options = {**raw["model"], "pretrained": True}
        model = build_model(options, cache).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 224, 224))
        assert output.shape == (1, 38) and bool(torch.isfinite(output).all())
        result.update(
            status="PASS_REAL_WEIGHTS_CPU_FORWARD",
            position_shape=list(model.get_parameter("pos_embed").shape),
            output_shape=list(output.shape),
            weight_files={
                p.relative_to(cache).as_posix(): sha256_file(p)
                for p in cache.rglob("*")
                if p.is_file()
                and p.stat().st_size > 1_000_000
                and not p.name.endswith(".incomplete")
            },
        )
        code = 0
    except Exception as exc:
        result.update(
            status="UNAVAILABLE_REAL_WEIGHTS",
            error=f"{type(exc).__name__}: {exc}",
            note="Download/load failed; no pretrained training or random fallback claimed.",
        )
        code = 2
    write_json(project / "reports/stage_c_weights.json", result)
    print(json.dumps(result, indent=2), file=sys.stdout if code == 0 else sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
