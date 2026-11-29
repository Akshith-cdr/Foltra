"""Generate a deterministic, documented notebook with no embedded execution results."""

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import nbformat

RECOVERY = (
    "If the session disconnects, rerun all cells; training resumes from last.pt "
    "at the last completed epoch. Unsaved partial-epoch work is replayed."
)

GPU = """
import os
import torch
CPU_TEST = os.environ.get("PLANTDISEASE_CPU_NOTEBOOK_TEST") == "1"
if CPU_TEST:
    print("CPU VALIDATION STUB: GPU availability and fp16 are NOT tested.")
elif not torch.cuda.is_available():
    raise RuntimeError("STOP: GPU missing. Select Runtime > Change runtime type > T4 GPU.")
else:
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
"""

MOUNT = """
from pathlib import Path
if CPU_TEST:
    DRIVE_ROOT = Path(os.environ["PLANTDISEASE_DRIVE_ROOT"])
    print("STUB: local directory replaces google.colab.drive.mount.")
else:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/plantdisease")
"""

PATHS = """
import hashlib
import json
BUNDLE_DIR = DRIVE_ROOT / "bundles"
PROJECT_ROOT = Path(os.environ.get("PLANTDISEASE_PROJECT_ROOT", "/content/plantdisease"))
FINAL_TEST_CONFIRMATION = ""  # Exact required string is printed in the FINAL TEST note.
GRAD_SCALER_INIT_SCALE = 1.0  # Fresh runs; None restores legacy omitted/default 65536.
if not BUNDLE_DIR.is_dir():
    raise RuntimeError(f"Drive path wrong: {BUNDLE_DIR}. Upload the complete bundle folder.")
def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
SUMS = {}
for line in (BUNDLE_DIR / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    if Path(name).name != name or len(digest) != 64 or name in SUMS:
        raise RuntimeError("Malformed SHA256SUMS.")
    if file_sha(BUNDLE_DIR / name) != digest:
        raise RuntimeError(f"Checksum mismatch: {name}. Recopy the bundle; do not prepare.")
    SUMS[name] = digest
    print(name, (BUNDLE_DIR / name).stat().st_size, "bytes: verified")
if not {"plantdisease_code.zip", "frozen_release.zip", "crop_cache.zip"} <= SUMS.keys():
    raise RuntimeError("Bundle lacks a required zip.")
"""

EXTRACT = """
import shutil
import stat
import sys
import zipfile
LOCAL_ZIPS = PROJECT_ROOT.parent / "bundle_zips"
LOCAL_ZIPS.mkdir(parents=True, exist_ok=True)
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
for name, digest in SUMS.items():
    if not name.endswith(".zip"):
        continue
    archive = LOCAL_ZIPS / name
    if not archive.exists() or file_sha(archive) != digest:
        temporary = archive.with_suffix(".copying")
        shutil.copyfile(BUNDLE_DIR / name, temporary)
        if file_sha(temporary) != digest:
            raise RuntimeError(f"Local copy checksum mismatch: {name}")
        temporary.replace(archive)
    receipt = PROJECT_ROOT / ".bundle_receipts" / f"{name}.json"
    with zipfile.ZipFile(archive) as source:
        names = set()
        for info in source.infolist():
            path = Path(info.filename)
            target = (PROJECT_ROOT / path).resolve()
            if (path.is_absolute() or ".." in path.parts or info.filename in names
                    or stat.S_ISLNK(info.external_attr >> 16)
                    or not target.is_relative_to(PROJECT_ROOT.resolve())):
                raise RuntimeError("Unsafe or duplicate bundle path.")
            names.add(info.filename)
        if receipt.exists():
            if json.loads(receipt.read_text())["sha256"] != digest:
                raise RuntimeError("Different bundle: use a fresh LOCAL /content/plantdisease.")
            print(name, "skip: already extracted")
        else:
            source.extractall(PROJECT_ROOT)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps({"sha256": digest}))
            print(name, "extracted locally")
        if name == "plantdisease_code.zip":
            # Verify executable code/config bytes even on the skip path before importing.
            for info in source.infolist():
                target = PROJECT_ROOT / info.filename
                if file_sha(target) != hashlib.sha256(source.read(info)).hexdigest():
                    raise RuntimeError(f"Extracted code checksum mismatch: {info.filename}")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["PYTHONPATH"] = str(PROJECT_ROOT / "src")
os.chdir(PROJECT_ROOT)
"""

DEPENDENCIES = """
from plantdisease.colab.environment import install_missing
ENVIRONMENT = install_missing(install=not CPU_TEST)
print("Never installed requirements-stage-*-lock.txt; existing core preserved.")
"""

VERIFY = """
from plantdisease.colab import runtime
CONFIG = runtime.configure(
    PROJECT_ROOT, DRIVE_ROOT, cpu_test=CPU_TEST,
    grad_scaler_init_scale=GRAD_SCALER_INIT_SCALE)
VERIFICATION = runtime.verify_data(
    PROJECT_ROOT, composites="composite_cache.zip" in SUMS)
print("Frozen release/cache verified. prepare is NEVER called.")
"""

SMOKE = """
with runtime.timed_cell(DRIVE_ROOT / "runs", "smoke",
                        mode="cpu_validation" if CPU_TEST else "production"):
    try:
        SMOKE_REPORT = runtime.smoke(PROJECT_ROOT, CONFIG, cpu_test=CPU_TEST)
    except Exception:
        print("FAIL: SMOKE did not complete; resolve the error before RUN_PLAN.")
        raise
"""


PLAN = """
# Edit toggles before the first run. Keep the same choices to resume.
# A suite matrix is immutable. Use a NEW SUITE_ID for additional presets.
# Compare against completed colab_v1 runs afterward with scripts/compare_runs.py.
RUN_PLAN = {
    "baseline": True,  # One toggle enables the PV-only control.
    "field_mix": False,  # Keep the completed colab_v1 reference untouched.
    "field_mix_compositing": False,  # Requires composite_cache.zip.
    "no_h": False, "no_s": False, "no_hs": False,
    "power_0": False, "power_1": False, "rrc_065": False,
}
SEEDS = [42]
SUITE_ID = "colab_v2"  # Fresh suite: explicit scale=1 changes config identity.
REFERENCE_PRESET = None  # Auto-select an enabled preset; or name one explicitly.
if CPU_TEST:
    RUN_PLAN = {"baseline": True, "field_mix": True}
MATRIX = runtime.make_run_plan(
    PROJECT_ROOT, CONFIG, RUN_PLAN, SMOKE_REPORT, cpu_test=CPU_TEST,
    reference=REFERENCE_PRESET)
if not CPU_TEST:
    MATRIX.update(seeds=SEEDS, suite_id=SUITE_ID)
    # Reprint the selected-seed estimate after overrides.
    import yaml
    plan = yaml.safe_load((PROJECT_ROOT / "configs/colab_plan.yaml").read_text())
    epochs = sum(plan["presets"][k]["epochs"]["lp"] + plan["presets"][k]["epochs"]["ft"]
                 for k in MATRIX["presets"])
    minutes = len(SEEDS) * epochs * SMOKE_REPORT["estimated_training_minutes_per_epoch"]
    print(f"Selected RUN_PLAN estimate: {minutes:.1f} min + validation/Drive/export overhead.")
"""

TRAIN = """
with runtime.timed_cell(DRIVE_ROOT / "runs", "train",
                        mode="cpu_validation" if CPU_TEST else "production"):
    COMPARISON = runtime.run_plan(PROJECT_ROOT, MATRIX, cpu_test=CPU_TEST)
    print("RUN_PLAN complete; only last.pt/best.pt training checkpoints retained.")
"""

RESULTS = """
from IPython.display import Image, display
SUITE_OUTPUT = runtime.show_results(PROJECT_ROOT, MATRIX)
display(Image(filename=str(SUITE_OUTPUT / "curves.png")))
print("comparison.csv:", SUITE_OUTPUT / "comparison.csv")
"""

CALIBRATION = """
BUNDLE = runtime.selected_bundle(PROJECT_ROOT, MATRIX)
print("Explicit reference/first-seed checkpoint:", BUNDLE.checkpoint)
CALIBRATION_PATH = runtime.calibrate_demo(BUNDLE)
"""

EXPORT = """
EXPORT_REPORT = runtime.export_selected(BUNDLE, cpu_test=CPU_TEST)
"""

PSEUDO = """
PSEUDO_LABELS = False
PSEUDO_REPORT = runtime.optional_pseudo(
    BUNDLE, CALIBRATION_PATH, DRIVE_ROOT, enabled=PSEUDO_LABELS)
"""

FINAL = """
# Default is an inert cell. No test images/annotations are in the bundles.
# Only set FINAL_TEST_CONFIRMATION after receiving separate approval for final use.
if CPU_TEST and FINAL_TEST_CONFIRMATION:
    raise RuntimeError("CPU notebook validation must leave the real final test gated.")
FINAL_STATUS = runtime.final_test(BUNDLE, CALIBRATION_PATH, FINAL_TEST_CONFIRMATION)
"""


def build_notebook(path: Path) -> None:
    specifications = [
        (
            "gpu",
            "GPU check",
            "Stops before Drive access if no GPU. CPU test mode is labelled.",
            GPU,
        ),
        (
            "drive",
            "Mount Drive",
            "Mount your own Drive; CPU validation substitutes a local folder.",
            MOUNT,
        ),
        (
            "paths",
            "Paths and uploaded checksums",
            "Upload the complete bundle. No raw datasets or weights are included.",
            PATHS,
        ),
        (
            "extract",
            "Copy and unzip locally",
            "JPEGs train from local /content, never from Drive. Existing verified "
            "extraction is reused.",
            EXTRACT,
        ),
        (
            "packages",
            "Core versions and missing packages",
            "Print core versions before/after. Missing extras only; pinned core "
            "constraints prevent upgrades.",
            DEPENDENCIES,
        ),
        (
            "verify",
            "Deep frozen release and cache checks",
            "Hash every crop/composite and verify the Stage A anchor. Never rerun prepare.",
            VERIFY,
        ),
        (
            "smoke",
            "SMOKE: real DINOv2 fp16",
            "Three logical batches, first warmup excluded. Throughput estimates "
            "exclude full VAL/Drive IO. CPU test uses a tiny FP32 stub.",
            SMOKE,
        ),
        (
            "plan",
            "RUN_PLAN toggles and time estimate",
            "Per-preset LP/FT epochs are in configs/colab_plan.yaml. Change SUITE_ID "
            "for a new plan. baseline/compositing each have one boolean toggle; "
            "use compare_runs.py against an older suite.",
            PLAN,
        ),
        (
            "train",
            "Train sequential presets with resume",
            "Drive output: runs/<run-id>/. last.pt/best.pt only; logical batch 32 "
            "survives physical batch halving.",
            TRAIN,
        ),
        (
            "results",
            "Ablation table and curves",
            "Paired source CIs use the common VAL cohort; scores remain optimistic.",
            RESULTS,
        ),
        (
            "calibration",
            "Calibration and validation API demo",
            "Same-VAL selection/calibration is optimistic. No test fitting or best- "
            "seed selection.",
            CALIBRATION,
        ),
        (
            "export",
            "ONNX / TorchScript export",
            "FP32 CPU export, logit/top-3 checks and CPU latency. Export failures "
            "must be read.",
            EXPORT,
        ),
        (
            "pseudo",
            "Optional pseudo-label proposals",
            "Default-off. Missing optional_data/unlabeled/ prints a skip. Held-out "
            "inputs are refused.",
            PSEUDO,
        ),
        (
            "final",
            "Gated FINAL TEST",
            "Can only run once per run-id. Exact confirmation: I CONFIRM ONE OFFICIAL "
            "PLANTDOC TEST RUN. Default empty variable does nothing. Requires "
            "separately supplied official files and the existing one-shot guard.",
            FINAL,
        ),
    ]
    cells: list[Any] = [
        nbformat.v4.new_markdown_cell(  # type: ignore[no-untyped-call]
            "# Plant disease: Colab training\n\n"
            "Frozen manifests and pre-crop caches only. Real official test stays gated.\n\n"
            + RECOVERY,
            id="introduction",
        )
    ]
    long_steps = {step[0] for step in specifications}
    for name, title, note, source in specifications:
        cells.append(
            nbformat.v4.new_markdown_cell(  # type: ignore[no-untyped-call]
                f"## {title}\n\n{note}" + ("\n\n" + RECOVERY if name in long_steps else ""),
                id=f"note-{name}",
            )
        )
        cells.append(
            nbformat.v4.new_code_cell(  # type: ignore[no-untyped-call]
                textwrap.dedent(source).strip(),
                id=f"code-{name}",
                metadata={"stage_e_step": name},
            )
        )
    notebook = nbformat.v4.new_notebook(  # type: ignore[no-untyped-call]
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {"name": "colab_train.ipynb"},
            "stage_e": {"schema_version": 1, "ordered_steps": [s[0] for s in specifications]},
        },
    )
    nbformat.validate(notebook)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)  # type: ignore[no-untyped-call]
    subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    print(f"Generated {path}: {len(specifications)} ordered code cells, no outputs.")
