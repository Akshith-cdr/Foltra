"""Fresh-root CPU checks with an independent venv and kernel-level checkout denial."""

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from plantdisease.colab.bundle import extract_archive, verify_sums
from plantdisease.errors import DataError
from plantdisease.reporting import write_json


def link_or_copy(source: str | Path, destination: str | Path) -> str:
    try:
        os.link(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)
    return str(destination)


def mirror_environment(destination: Path) -> Path:
    # Hardlink immutable dependency files, not project code or editable-install pointers.
    shutil.copytree(
        sys.prefix,
        destination,
        symlinks=True,
        copy_function=link_or_copy,
        ignore=shutil.ignore_patterns(
            "__pycache__", "__editable__*", "plantdisease-*.dist-info"
        ),
    )
    python = destination / "bin/python"
    if not python.is_file():
        raise DataError("Self-test requires the project venv Python.")
    return python


def isolation_probe(blocked: Path) -> dict[str, Any]:
    from plantdisease.colab.isolation import restrict_filesystem

    abi = restrict_filesystem()
    denied = []
    for name in ["plantdisease/README.md", "Datasets/plantdoc/train/img"]:
        path = blocked / name
        try:
            if name.endswith("img"):
                list(path.iterdir())
            else:
                path.read_bytes()
        except PermissionError:
            denied.append(name)
        else:
            raise DataError(f"Original checkout/data unexpectedly accessible: {path}")
    if any(str(blocked) in str(p) for p in sys.path):
        raise DataError("Original source leaked into the isolated Python import path.")
    import plantdisease

    module_path = str(plantdisease.__file__)
    if str(blocked) in module_path:
        raise DataError("Imported original project code.")
    return {
        "landlock_abi": abi,
        "denied_original_paths": denied,
        "package_imported_from": module_path,
        "venv": sys.prefix,
    }


def execute_notebook(
    project: Path, drive: Path, results: Path, *, resume_pass: bool = False
) -> dict[str, Any]:
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    kernel_dir = project.parent / "kernels"
    spec = kernel_dir / "isolated"
    spec.mkdir(parents=True, exist_ok=True)
    write_json(
        spec / "kernel.json",
        {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "isolated stage E CPU",
            "language": "python",
        },
    )
    manager = KernelManager(
        kernel_name="isolated",
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_dir)]),
    )
    notebook = nbformat.read(  # type: ignore[no-untyped-call]
        drive / "bundles/colab_train.ipynb", as_version=4
    )
    expected = notebook.metadata["stage_e"]["ordered_steps"]
    client = NotebookClient(
        notebook, km=manager, timeout=1200, resources={"metadata": {"path": str(project)}}
    )

    def completed(cell: Any, cell_index: int, **kwargs: Any) -> None:
        if cell.cell_type == "code":
            print(
                f"Executed notebook cell {cell_index}: {cell.metadata['stage_e_step']}",
                flush=True,
            )

    client.on_cell_executed = completed
    try:
        client.execute(cwd=str(project), env=dict(os.environ))
    finally:
        if client.kc is not None:
            client.kc.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    actual = [c.metadata["stage_e_step"] for c in code]
    counts = [c.execution_count for c in code]
    if actual != expected or counts != list(range(1, len(code) + 1)):
        raise DataError("Notebook did not execute all cells in order.")
    if any(output.output_type == "error" for cell in code for output in cell.outputs):
        raise DataError("Notebook contains an error output.")
    final_output = "".join(o.get("text", "") for o in code[-1].outputs)
    if "SKIPPED" not in final_output:
        raise DataError("Notebook final test was not visibly gated.")
    nbformat.write(notebook, results / "executed_notebook.ipynb")  # type: ignore[no-untyped-call]
    report = {
        "status": "PASS",
        "executed_code_cells": len(code),
        "ordered_steps": actual,
        "execution_counts": counts,
        "errors": 0,
        "official_test_used": False,
        "final_test_status": "SKIPPED",
        "stubs": [
            "GPU presence check bypassed explicitly; CPU mode printed",
            "google.colab.drive.mount replaced by a fresh local fake Drive directory",
            "/content and Drive roots replaced by /tmp environment/YAML overrides",
            "real pretrained DINOv2/fp16 replaced by tiny randomly initialized ViT/fp32",
            "training reduced to one epoch/two batches; bootstrap reduced to 10 draws",
            "dependency install disabled; isolated venv already contains every package",
        ],
        "not_stubbed": [
            "zip SHA256SUMS checks, real copying/extraction and skip paths",
            "Stage A anchor and every real cached crop/composite hash",
            "real cached development images, transforms, sampler, CutMix and training",
            "checkpoints/resume, paired comparisons, curves, calibration/API",
            "actual tiny-model ONNX/TorchScript exports and equivalence",
            "default-off pseudo skip and the inert final-test string gate",
        ],
    }
    write_json(results / "notebook_execution.json", report)
    if not resume_pass:
        from plantdisease.data.records import sha256_file

        saved = sorted((drive / "runs").glob("*/last.pt"))
        saved += sorted((drive / "runs").glob("*/best.pt"))
        saved += sorted((drive / "runs").glob("*/comparison.csv"))
        saved += sorted((drive / "runs").glob("*/export/model.*"))
        before = {str(p): sha256_file(p) for p in saved}
        print("RERUN_ALL_RESUME: executing the same 14 cells in a fresh kernel.", flush=True)
        resumed = execute_notebook(project, drive, results, resume_pass=True)
        if any(sha256_file(Path(name)) != digest for name, digest in before.items()):
            raise DataError("Rerun-all changed a completed checkpoint/comparison/export.")
        report["rerun_all_resume"] = {
            "executed_code_cells": resumed["executed_code_cells"],
            "errors": resumed["errors"],
            "preserved_files": len(before),
            "checkpoint_comparison_export_bytes_unchanged": True,
            "same_raw_free_isolated_roots": True,
        }
        write_json(results / "notebook_execution.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def child(project: Path, drive: Path, blocked: Path, results: Path, mode: str) -> None:
    probe = isolation_probe(blocked)
    print("ISOLATION:", json.dumps(probe), flush=True)
    results.mkdir(parents=True, exist_ok=True)
    if mode == "notebook":
        report = execute_notebook(project, drive, results)
    else:
        from plantdisease.colab.runtime import configure, smoke, unpack_bundles, verify_data

        unpack_bundles(drive / "bundles", project)
        config = configure(project, drive, cpu_test=True)
        verify = verify_data(
            project, composites=(drive / "bundles/composite_cache.zip").exists()
        )
        if Path(os.environ["PLANTDISEASE_DATASET_ROOT"]).exists():
            raise DataError("The isolated self-test must have no raw dataset folder.")
        report = {
            "status": "PASS",
            "mode": "CPU_REAL_SUBSET_BUNDLE_SELF_TEST",
            "verification": verify,
            "smoke": smoke(project, config, cpu_test=True),
            "official_test_used": False,
            "raw_dataset_present": False,
        }
    report["isolation"] = probe
    write_json(results / "result.json", report)
    print(f"{mode.upper()} SELF-TEST: PASS", flush=True)


def run_isolated(bundle: Path, reports: Path, *, mode: str = "bundle") -> dict[str, Any]:
    bundle, reports = bundle.resolve(), reports.resolve()
    sums = verify_sums(bundle)
    reports.mkdir(parents=True, exist_ok=True)
    log = reports / f"stage_e_{mode}_output.txt"
    # All code/data paths inside the child are fresh /tmp paths; /home is denied.
    with tempfile.TemporaryDirectory(prefix=f"plantdisease_stage_e_{mode}_") as folder:
        root = Path(folder)
        python = mirror_environment(root / "venv")
        drive = root / "drive"
        incoming = drive / "bundles"
        incoming.mkdir(parents=True)
        for path in bundle.iterdir():
            if path.is_file():
                link_or_copy(path, incoming / path.name)
        project = root / "content/plantdisease"
        extract_archive(
            incoming / "plantdisease_code.zip", project, sums["plantdisease_code.zip"]
        )
        env = dict(os.environ)
        env.update(
            {
                "PYTHONPATH": str(project / "src"),
                "PYTHONNOUSERSITE": "1",
                "PLANTDISEASE_CPU_NOTEBOOK_TEST": "1",
                "PLANTDISEASE_PROJECT_ROOT": str(project),
                "PLANTDISEASE_DRIVE_ROOT": str(drive),
                "PLANTDISEASE_DATASET_ROOT": str(root / "NO_RAW_DATASETS"),
                "PLANTDISEASE_CACHE_ROOT": "artifacts/stage_b_v1",
                "JUPYTER_CONFIG_DIR": str(root / "jupyter/config"),
                "JUPYTER_DATA_DIR": str(root / "jupyter/data"),
                "JUPYTER_RUNTIME_DIR": str(root / "jupyter/runtime"),
                "IPYTHONDIR": str(root / "ipython"),
                "MPLCONFIGDIR": str(root / "matplotlib"),
                "XDG_CACHE_HOME": str(root / "cache"),
                "HF_HOME": str(root / "hf"),
                "PYTHONPYCACHEPREFIX": str(root / "pycache"),
                "MPLBACKEND": "Agg",
            }
        )
        for name in [
            "JUPYTER_CONFIG_DIR",
            "JUPYTER_DATA_DIR",
            "JUPYTER_RUNTIME_DIR",
            "IPYTHONDIR",
        ]:
            Path(env[name]).mkdir(parents=True, exist_ok=True)
        blocked = Path(__file__).resolve().parents[4]  # Original FOLTRA, not the nested repo.
        results = root / "results"
        with log.open("w") as stream:
            completed = subprocess.run(
                [
                    str(python),
                    "-m",
                    "plantdisease.colab.validation",
                    "--child",
                    "--project",
                    str(project),
                    "--drive",
                    str(drive),
                    "--blocked",
                    str(blocked),
                    "--results",
                    str(results),
                    "--mode",
                    mode,
                ],
                cwd=project,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(log.read_text(), flush=True)
        if completed.returncode:
            raise DataError(f"Isolated {mode} validation failed; see {log}.")
        report: dict[str, Any] = json.loads((results / "result.json").read_text())
        report["validated_bundle_sha256s"] = sums
        write_json(reports / f"stage_e_{mode}_validation.json", report)
        if mode == "notebook":
            shutil.copyfile(
                results / "executed_notebook.ipynb", reports / "stage_e_executed_notebook.ipynb"
            )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--blocked", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--mode", choices=["bundle", "notebook"], default="bundle")
    args = parser.parse_args()
    child(args.project, args.drive, args.blocked, args.results, args.mode)


if __name__ == "__main__":
    main()
