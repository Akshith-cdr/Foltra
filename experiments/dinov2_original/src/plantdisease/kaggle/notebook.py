"""Deterministic Kaggle notebook generation; no execution results are embedded."""

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import nbformat

from plantdisease.colab.notebook import DEPENDENCIES

SETTINGS = """
import os
from pathlib import Path
import torch
RUN_PRESET = "field_mix_compositing"  # or "baseline" or "field_mix"; ONE per run.
DATASET_SLUG = "plantdisease-bundle-v2"  # Set to your attached Kaggle Dataset slug.
GRAD_SCALER_INIT_SCALE = 1.0  # Identical to bundle v2; do not change.
FINAL_TEST_CONFIRMATION = ""  # Inert unless the exact string in the final note is set.
CPU_TEST = os.environ.get("PLANTDISEASE_CPU_NOTEBOOK_TEST") == "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if CPU_TEST:
    print("CPU VALIDATION STUB: no GPU/fp16 claim; training is forbidden by harness.")
elif not torch.cuda.is_available():
    raise RuntimeError("STOP: no GPU. Enable a GPU accelerator in Kaggle Settings and rerun.")
else:
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__)
if RUN_PRESET not in {"field_mix_compositing", "baseline", "field_mix"}:
    raise ValueError("STOP: invalid RUN_PRESET.")
BUNDLE_DIR = Path("/kaggle/input") / DATASET_SLUG
WORKING_ROOT = Path("/kaggle/working")
PROJECT_ROOT = Path("/tmp/plantdisease_kaggle")
if CPU_TEST:
    BUNDLE_DIR = Path(os.environ["PLANTDISEASE_KAGGLE_INPUT"])
    WORKING_ROOT = Path(os.environ["PLANTDISEASE_KAGGLE_WORKING"])
    PROJECT_ROOT = Path(os.environ["PLANTDISEASE_PROJECT_ROOT"])
WORKING_ROOT.mkdir(parents=True, exist_ok=True)
print("Input:", BUNDLE_DIR, "scratch:", PROJECT_ROOT, "outputs:", WORKING_ROOT / "runs")
"""

CHECKSUMS = """
import hashlib
import json
import re
if not BUNDLE_DIR.is_dir():
    raise RuntimeError(f"STOP: missing {BUNDLE_DIR}. Attach the Dataset and set DATASET_SLUG.")
def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
SUMS = {}
for line in (BUNDLE_DIR / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    if (Path(name).name != name or not re.fullmatch("[0-9a-f]{64}", digest)
            or name in SUMS):
        raise RuntimeError("STOP: malformed SHA256SUMS.")
    if not (BUNDLE_DIR / name).is_file() or file_sha(BUNDLE_DIR / name) != digest:
        raise RuntimeError(f"STOP: missing/bad checksum: {name}. Re-upload bundle.")
    SUMS[name] = digest
    print(name, (BUNDLE_DIR / name).stat().st_size, "bytes: verified")
REQUIRED = {"plantdisease_code.zip.bin", "frozen_release.zip.bin", "crop_cache.zip.bin",
            "composite_cache.zip.bin", "kaggle_train.ipynb", "bundle_manifest.json"}
if set(SUMS) != REQUIRED:
    raise RuntimeError("STOP: upload all seven bundle files unchanged.")
print("All uploaded SHA-256 values match BEFORE extraction.")
"""

EXTRACT = """
import stat
import sys
import zipfile
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
for name, digest in SUMS.items():
    if not name.endswith(".zip.bin"):
        continue
    receipt = PROJECT_ROOT / ".bundle_receipts" / f"{name}.json"
    with zipfile.ZipFile(BUNDLE_DIR / name) as archive:
        names = set()
        for info in archive.infolist():
            path = Path(info.filename)
            target = (PROJECT_ROOT / path).resolve()
            if (path.is_absolute() or ".." in path.parts or info.filename in names
                    or stat.S_ISLNK(info.external_attr >> 16)
                    or not target.is_relative_to(PROJECT_ROOT.resolve())):
                raise RuntimeError("STOP: unsafe or duplicate archive path.")
            names.add(info.filename)
        if receipt.exists():
            if json.loads(receipt.read_text())["sha256"] != digest:
                raise RuntimeError("STOP: different bundle. Use a fresh /tmp extraction.")
            print(name, "already extracted")
        else:
            archive.extractall(PROJECT_ROOT)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps({"sha256": digest}))
            print(name, "extracted to scratch")
        if name == "plantdisease_code.zip.bin":
            for info in archive.infolist():
                if file_sha(PROJECT_ROOT / info.filename) != hashlib.sha256(
                        archive.read(info)).hexdigest():
                    raise RuntimeError(f"STOP: extracted code changed: {info.filename}")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["PYTHONPATH"] = str(PROJECT_ROOT / "src")
os.chdir(PROJECT_ROOT)
"""

VERIFY = """
from plantdisease.colab import runtime as colab_runtime
from plantdisease.kaggle import runtime
CONFIG = runtime.configure(PROJECT_ROOT, WORKING_ROOT, RUN_PRESET, cpu_test=CPU_TEST)
VERIFICATION = colab_runtime.verify_data(PROJECT_ROOT, composites=True)
MATRIX = runtime.make_plan(PROJECT_ROOT, CONFIG, RUN_PRESET)
print("ONE preset:", RUN_PRESET, "seeds:", MATRIX["seeds"],
      "LP/FT:", MATRIX["presets"][RUN_PRESET]["epochs"], "scaler:", GRAD_SCALER_INIT_SCALE)
print("Frozen v2 data verified; prepare is never called.")
"""

WEIGHTS = """
if CPU_TEST:
    print("STUB: no DINOv2 download, no internet/GPU validation.")
else:
    WEIGHTS_PATH = runtime.ensure_weights(PROJECT_ROOT, CONFIG)
"""

BUDGET = """
BUDGET_REPORT = runtime.output_budget(WORKING_ROOT)
print("Scratch: /tmp. Saved outputs: /kaggle/working/runs.")
"""

SMOKE = """
with colab_runtime.timed_cell(WORKING_ROOT / "runs", "smoke",
                             mode="cpu_stub" if CPU_TEST else "production"):
    try:
        SMOKE_REPORT = runtime.smoke(PROJECT_ROOT, CONFIG, cpu_test=CPU_TEST)
    except Exception:
        print("FAIL: smoke did not complete. Resolve the error before training.")
        raise
if SMOKE_REPORT["status"] != "PASS":
    raise RuntimeError("FAIL: smoke must pass before training.")
"""

TRAIN = """
if SMOKE_REPORT["status"] != "PASS":
    raise RuntimeError("STOP: rerun and pass the smoke cell first.")
with colab_runtime.timed_cell(WORKING_ROOT / "runs", "train",
                             mode="cpu_stub" if CPU_TEST else "production"):
    COMPARISON = runtime.run_plan(PROJECT_ROOT, MATRIX)
print("Preset complete. Resume reuses last.pt, optimizer, scheduler, scaler and RNG state.")
print("Saved: last.pt/best.pt and compact validation metrics/provenance.")
"""

RESULTS = """
from IPython.display import Image, display
SUITE_OUTPUT = runtime.validation_outputs(PROJECT_ROOT, MATRIX)
display(Image(filename=str(SUITE_OUTPUT / "curves.png")))
print("VAL comparison:", SUITE_OUTPUT / "comparison.csv")
ACTUAL_OUTPUT_BYTES = sum(p.stat().st_size for p in WORKING_ROOT.rglob("*") if p.is_file())
print("Actual output bytes / limit:", ACTUAL_OUTPUT_BYTES, "/", runtime.OUTPUT_LIMIT)
if ACTUAL_OUTPUT_BYTES >= runtime.OUTPUT_LIMIT:
    raise RuntimeError("STOP: saved output limit exceeded.")
"""

FINAL = """
if FINAL_TEST_CONFIRMATION != colab_runtime.FINAL_CONFIRMATION:
    print("SKIPPED: exact FINAL_TEST_CONFIRMATION string not set; no test data accessed.")
elif CPU_TEST:
    raise RuntimeError("CPU validation must leave final test gated.")
else:
    from plantdisease.inference.final_test import official_factory
    BUNDLE = colab_runtime.selected_bundle(PROJECT_ROOT, MATRIX)
    official_factory(BUNDLE)  # Folder/label-map/checkpoint preflight before calibration/guard.
    CALIBRATION_PATH = colab_runtime.calibrate_demo(BUNDLE)
    FINAL_STATUS = colab_runtime.final_test(BUNDLE, CALIBRATION_PATH, FINAL_TEST_CONFIRMATION)
"""


def build_notebook(path: Path) -> None:
    steps = [
        (
            "settings",
            "Settings and GPU",
            "Attach your private Dataset; enable GPU and Internet.",
            SETTINGS,
        ),
        (
            "checksums",
            "Verify upload integrity",
            "Opaque .zip.bin names prevent auto-extraction.",
            CHECKSUMS,
        ),
        (
            "extract",
            "Extract into scratch",
            "Reuse verified extraction; never mount Drive.",
            EXTRACT,
        ),
        (
            "packages",
            "Dependencies",
            "Keep preinstalled core versions; install missing extras.",
            DEPENDENCIES,
        ),
        (
            "verify",
            "Frozen v2 recipe and data",
            "One preset, seed 42, scaler initial scale 1.0.",
            VERIFY,
        ),
        (
            "weights",
            "DINOv2 weight cache / download",
            "Stop clearly if required download fails.",
            WEIGHTS,
        ),
        (
            "budget",
            "Output budget",
            "Kaggle saves up to 20 GB under /kaggle/working. "
            "Source: https://www.kaggle.com/docs/notebooks#technical-specifications",
            BUDGET,
        ),
        (
            "smoke",
            "SMOKE: real DINOv2 fp16",
            "Three real logical batches; first warmup excluded. "
            "Forward only; samples/sec measures inference speed, not training speed.",
            SMOKE,
        ),
        (
            "train",
            "Train the selected preset",
            "Existing last.pt resumes the last complete epoch. "
            "Partial epochs replay; keep the same preset/config to resume.",
            TRAIN,
        ),
        (
            "results",
            "Validation outputs",
            "Best-checkpoint fixed-38 metrics, per-class tables, "
            "confusion matrices and curves. Same-VAL selection is optimistic.",
            RESULTS,
        ),
        (
            "final",
            "Gated FINAL TEST",
            "Default inert. Separate approval and official test files "
            "are required. Exact string: I CONFIRM ONE OFFICIAL PLANTDOC TEST RUN. "
            "Prerequisites are checked before the one-shot guard records started.",
            FINAL,
        ),
    ]
    cells: list[Any] = [
        nbformat.v4.new_markdown_cell(  # type: ignore[no-untyped-call]
            "# Plant disease: Kaggle training (bundle v2)\n\n"
            "Set DATASET_SLUG and RUN_PRESET in the first cell, then Run All. "
            "Training runs only when you execute this notebook on Kaggle. "
            "No official test runs by default.\n\n"
            "Rerun cells to resume while /kaggle/working exists. A new Kaggle session or "
            "Save & Run All may start clean: restore saved runs to /kaggle/working/runs "
            "before resuming. Scratch extraction is recreated from the attached Dataset.",
            id="introduction",
        )
    ]
    for name, title, note, source in steps:
        cells.append(
            nbformat.v4.new_markdown_cell(  # type: ignore[no-untyped-call]
                f"## {title}\n\n{note}", id=f"note-{name}"
            )
        )
        cells.append(
            nbformat.v4.new_code_cell(  # type: ignore[no-untyped-call]
                textwrap.dedent(source).strip(),
                id=f"code-{name}",
                metadata={"kaggle_step": name},
            )
        )
    notebook = nbformat.v4.new_notebook(  # type: ignore[no-untyped-call]
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "kaggle_pipeline": {"ordered_steps": [s[0] for s in steps]},
        },
    )
    nbformat.validate(notebook)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)  # type: ignore[no-untyped-call]
    subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    print(f"Generated {path}: {len(steps)} code cells, no outputs.")
