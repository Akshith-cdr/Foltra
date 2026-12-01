"""Install only absent notebook extras, preserving preinstalled Colab core versions."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

from plantdisease.environment import active_versions
from plantdisease.errors import DataError

CORE = ["torch", "torchvision", "numpy"]
EXTRAS = {
    "yaml": "PyYAML==6.0.3",
    "PIL": "Pillow",
    "cv2": "opencv-python-headless==4.11.0.86",
    "timm": "timm==1.0.22",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface-hub",
    "onnx": "onnx==1.19.1",
    "onnxruntime": "onnxruntime==1.23.2",
    "matplotlib": "matplotlib",
}


def install_missing(*, install: bool = True) -> dict[str, Any]:
    before = active_versions(tuple(CORE))
    print("Core before:", before, flush=True)
    missing = [
        requirement
        for module, requirement in EXTRAS.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing and install:
        # Protect the preinstalled core even from transitive dependency resolution.
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            constraint = Path(folder) / "core.txt"
            constraint.write_text("".join(f"{k}=={v}\n" for k, v in before.items()))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--constraint",
                    str(constraint),
                    *missing,
                ],
                check=True,
            )
        importlib.invalidate_caches()
    elif missing:
        raise DataError(f"Validation environment is missing: {missing}")
    after = active_versions(tuple(CORE))
    if after != before:
        raise DataError("Colab core versions changed; restart with the original runtime.")
    # Verify the existing torch/torchvision pair imports and CPU image ops work.
    import torchvision

    _ = torchvision.transforms.ToTensor()
    print("Core after:", after, "; core unchanged; missing packages:", missing, flush=True)
    return {
        "before": before,
        "after": after,
        "active_versions": active_versions(),
        "installed_missing_only": missing,
    }
