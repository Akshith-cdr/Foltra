"""Execute notebook orchestration in a fresh CPU kernel, forbidding optimizer work."""

import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from plantdisease.data.records import sha256_file
from plantdisease.reporting import write_json


def install_stubs(runtime: Any, project: Path, drive: Path) -> None:
    """Explicit fixtures for steps that would train, fit, infer or need real data."""
    from plantdisease.inference.ablations import run_suite

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("NO_TRAINING validation attempted optimizer/backward work")

    import torch

    import plantdisease.training.engine as engine
    import plantdisease.training.runner as runner

    torch.optim.AdamW.step = forbidden  # type: ignore[method-assign]
    torch.Tensor.backward = forbidden  # type: ignore[method-assign]
    engine.fit = forbidden  # type: ignore[assignment]
    vars(runner)["fit"] = forbidden
    runtime.fit = forbidden

    def fake_train(
        project: Path, config: Path, run_id: str, directory: Path, resume: bool
    ) -> None:
        directory.mkdir(exist_ok=True)
        write_json(
            directory / "history.json",
            [
                {
                    "epoch": 0,
                    "mean_loss": 0.0,
                    "plantdoc_val_macro_f1": 2 / 38,
                    "fixture_only_no_training": True,
                }
            ],
        )
        print(f"STUB NO TRAINING: {run_id}", flush=True)

    def collect(project: Path, run: Path) -> list[dict[str, str]]:
        return [
            {
                "object_id": str(i),
                "source_id": str(i // 4),
                "role": "val",
                "origin": "pd_train",
                "target": str(i % 2),
                "predicted": str(i % 2),
            }
            for i in range(24)
        ]

    def fake_plan(project: Path, matrix: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
        return run_suite(project, matrix, resume=True, train=fake_train, collect=collect)

    def fake_calibrate(bundle: Any) -> Path:
        path = drive / "fixture_calibration.json"
        write_json(path, {"status": "STUB_NO_CALIBRATION_FIT"})
        return path

    runtime.verify_data = lambda *a, **kw: {"status": "STUB_NO_REAL_DATA_VERIFICATION"}
    runtime.smoke = lambda *a, **kw: {
        "status": "STUB_NO_TRAINING",
        "estimated_training_minutes_per_epoch": 0.001,
    }
    runtime.run_plan = fake_plan
    runtime.selected_bundle = lambda *a: SimpleNamespace(checkpoint="STUB_NO_CHECKPOINT")
    runtime.calibrate_demo = fake_calibrate
    runtime.export_selected = lambda *a, **kw: {"status": "STUB_NO_EXPORT"}
    runtime.optional_pseudo = lambda *a, **kw: {"status": "SKIPPED_NO_TRAINING_FIXTURE"}
    print("NO_TRAINING fixtures installed; backward/AdamW/fit are forbidden.", flush=True)


def execute_no_training(project: Path, reports: Path) -> dict[str, Any]:
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    project, reports = project.resolve(), reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="plantdisease_no_training_") as folder:
        root = Path(folder)
        drive, extracted = root / "drive", root / "content/plantdisease"
        incoming = drive / "bundles"
        incoming.mkdir(parents=True)
        # Fresh code is zipped and extracted by the actual notebook cells.
        with zipfile.ZipFile(incoming / "plantdisease_code.zip", "w") as archive:
            for directory in ["src", "configs"]:
                for path in sorted((project / directory).rglob("*")):
                    if path.is_file() and path.suffix in {".py", ".yaml", ".json"}:
                        archive.write(path, path.relative_to(project))
        for name in ["frozen_release.zip", "crop_cache.zip"]:
            with zipfile.ZipFile(incoming / name, "w") as archive:
                archive.writestr(name + ".fixture", "NO REAL DATA: orchestration only")
        shutil.copyfile(project / "notebooks/colab_train.ipynb", incoming / "colab_train.ipynb")
        (incoming / "SHA256SUMS").write_text(
            "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(incoming.iterdir()))
        )
        notebook = nbformat.read(incoming / "colab_train.ipynb", as_version=4)  # type: ignore[no-untyped-call]
        for cell in notebook.cells:
            if cell.cell_type == "code" and cell.metadata.stage_e_step == "verify":
                cell.source = cell.source.replace(
                    "VERIFICATION = runtime.verify_data(",
                    "from plantdisease.colab.validation_no_training import install_stubs\n"
                    "install_stubs(runtime, PROJECT_ROOT, DRIVE_ROOT)\n"
                    "VERIFICATION = runtime.verify_data(",
                )
        kernels = root / "kernels"
        (kernels / "validation").mkdir(parents=True)
        write_json(
            kernels / "validation/kernel.json",
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "No training CPU validation",
                "language": "python",
            },
        )
        manager = KernelManager(
            kernel_name="validation",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
        )
        client = NotebookClient(
            notebook, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}
        )
        env = {
            **os.environ,
            "PLANTDISEASE_CPU_NOTEBOOK_TEST": "1",
            "PLANTDISEASE_PROJECT_ROOT": str(extracted),
            "PLANTDISEASE_DRIVE_ROOT": str(drive),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLCONFIGDIR": str(root / "matplotlib"),
        }
        try:
            client.execute(cwd=str(root), env=env)
        finally:
            if client.kc is not None:
                client.kc.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        code = [c for c in notebook.cells if c.cell_type == "code"]
        for c in code:
            print(f"CELL {c.execution_count}: {c.metadata.stage_e_step}: PASS", flush=True)
        assert [c.execution_count for c in code] == list(range(1, 15))
        assert [
            c.metadata.stage_e_step for c in code
        ] == notebook.metadata.stage_e.ordered_steps
        assert not any(o.output_type == "error" for c in code for o in c.outputs)
        assert "SKIPPED" in "".join(o.get("text", "") for o in code[-1].outputs)
        log = drive / "runs/cell_events.jsonl"
        events = [json.loads(s) for s in log.read_text().splitlines()]
        assert [(e["cell"], e["event"]) for e in events] == [
            ("smoke", "started"),
            ("smoke", "completed"),
            ("train", "started"),
            ("train", "completed"),
        ]
        assert all(set(e["active_versions"]) == {"torch", "timm", "numpy"} for e in events)
        nbformat.write(notebook, reports / "executed_notebook.ipynb")  # type: ignore[no-untyped-call]
        shutil.copyfile(log, reports / "cell_events.jsonl")
        report = {
            "status": "PASS",
            "executed_code_cells": 14,
            "errors": 0,
            "ordered_steps": [c.metadata.stage_e_step for c in code],
            "optimizer_steps": 0,
            "official_test_used": False,
            "cell_timing_events": events,
            "stubs": [
                "GPU/Drive CPU substitutes",
                "fixture data ZIPs and deep-data verification",
                "smoke and training (fit/backward/AdamW forbidden)",
                "checkpoint loading, calibration/API, export and pseudo-label outputs",
            ],
            "real_checks": [
                "current source fresh ZIP copying/extraction and SHA256",
                "active package versions",
                "runtime config/scaler option",
                "suite/paired-bootstrap orchestration on hand-labelled predictions",
                "plots",
                "UTC cell timing",
                "inert final-test gate",
            ],
            "untested": [
                "real cache hashes",
                "GPU/fp16/scaler convergence",
                "training/resume",
                "real export/calibration",
                "actual Colab/Drive/network",
            ],
        }
        write_json(reports / "notebook_execution.json", report)
        print("NBCLIENT NO-TRAINING: PASS; 14/14 cells, 0 errors, 0 optimizer steps.")
        return report
