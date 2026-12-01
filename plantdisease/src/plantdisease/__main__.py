"""Stage A command line with actionable input errors and no training command."""

import argparse
import json
import sys
from pathlib import Path

from plantdisease.config import load_config
from plantdisease.data.manifests import read_development_manifest
from plantdisease.errors import DataError
from plantdisease.pipeline import inspect_data, prepare


def main() -> int:
    """Run inspection or the explicit one-time overlap/split preparation."""
    parser = argparse.ArgumentParser(description="Stage A plant-disease data tools (CPU only)")
    parser.add_argument("command", choices=["inspect", "prepare", "policy"])
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.command == "policy":
            result = {
                role: len(read_development_manifest(cfg, role)) for role in ["train", "val"]
            }
        else:
            result = inspect_data(cfg) if args.command == "inspect" else prepare(cfg)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (DataError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
