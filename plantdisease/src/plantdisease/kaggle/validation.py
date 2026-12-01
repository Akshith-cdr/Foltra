"""Execute actual Kaggle upload bytes with nbclient; prohibit all training/test work."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from plantdisease.reporting import write_csv, write_json


def install_stubs(runtime: Any, project: Path) -> None:
    """Keep real checksum/extraction/data/tiny-forward checks; stub only training outputs."""
    import plantdisease.training.engine as engine
    import plantdisease.training.runner as runner
    from plantdisease.inference import final_test
    from plantdisease.kaggle import runtime as kaggle

    assert Path(kaggle.__file__).resolve().is_relative_to(project.resolve())

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "NO TRAINING/TEST: backward, optimizer, fit or final test attempted"
        )

    torch.Tensor.backward = forbidden  # type: ignore[method-assign]
    torch.optim.AdamW.step = forbidden  # type: ignore[method-assign]
    engine.fit = forbidden
    vars(runner)["fit"] = forbidden
    final_test.one_shot = forbidden
    final_test.official_factory = forbidden
    kaggle.ensure_weights = forbidden
    calls: list[dict[str, Any]] = []

    def fake_launch(command: list[str], **kwargs: Any) -> None:
        import yaml

        assert "--compact-outputs" in command and "train" in command
        raw = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        run_id = command[command.index("--run-id") + 1]
        run = Path(raw["paths"]["output_root"]) / run_id
        resuming = (run / "last.pt").exists()
        assert ("--resume" in command) == resuming
        if resuming:
            assert Path(command[command.index("--resume") + 1]) == run / "last.pt"
        else:
            run.mkdir(parents=True)
            (run / "epoch_000").mkdir()
            (run / "last.pt").write_bytes(b"STUB checkpoint: no optimizer steps")
            (run / "best.pt").write_bytes(b"STUB best checkpoint: no model trained")
            write_json(
                run / "history.json",
                [
                    {
                        "epoch": 0,
                        "mean_loss": 0.0,
                        "plantdoc_val_macro_f1": 2 / 38,
                        "fixture_only_no_training": True,
                    }
                ],
            )
            write_json(
                run / "epoch_000/metrics.json",
                {
                    "plantdoc_val": {"status": "STUB_HAND_LABELLED_FIXTURE"},
                    "plantvillage_val": {"status": "STUB_HAND_LABELLED_FIXTURE"},
                },
            )
            write_csv(
                run / "best_val_predictions.csv",
                [
                    {
                        "object_id": str(i),
                        "source_id": str(i // 4),
                        "role": "val",
                        "origin": "pd_train",
                        "target_index": str(i % 2),
                        "prediction": str(i % 2),
                    }
                    for i in range(24)
                ],
            )
        calls.append({"run_id": run_id, "resume": resuming})
        write_json(project / "stub_launches.json", calls)
        print(f"STUB NO TRAINING: {run_id}; --resume={resuming}; optimizer steps=0")

    runtime.subprocess = SimpleNamespace(run=fake_launch)
    print(
        "Stubs installed: fit/backward/AdamW/final-test/download forbidden. "
        "Training produces hand-labelled metric fixtures only."
    )


def execute_bundle(
    project: Path,
    bundle: Path,
    reports: Path,
    presets: tuple[str, ...] = ("field_mix_compositing", "baseline", "field_mix"),
) -> dict[str, Any]:
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    reports.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="kaggle_cpu_") as folder:
        root = Path(folder)
        extracted, working = root / "scratch/project", root / "working"
        kernels = root / "kernels"
        (kernels / "kaggle_cpu").mkdir(parents=True)
        write_json(
            kernels / "kaggle_cpu/kernel.json",
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Kaggle CPU stubs, no training",
                "language": "python",
            },
        )
        for preset in presets:
            notebook = nbformat.read(bundle / "kaggle_train.ipynb", as_version=4)  # type: ignore[no-untyped-call]
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                step = cell.metadata.kaggle_step
                if step == "settings":
                    cell.source = cell.source.replace(
                        'RUN_PRESET = "field_mix_compositing"', f'RUN_PRESET = "{preset}"'
                    )
                if step == "verify":
                    cell.source = cell.source.replace(
                        "CONFIG = runtime.configure(",
                        "from plantdisease.kaggle.validation import install_stubs\n"
                        "install_stubs(runtime, PROJECT_ROOT)\nCONFIG = runtime.configure(",
                    )
                if step == "train":
                    # Exercise the actual CLI command/resume selection twice, with no training.
                    cell.source += "\nRESUMED = runtime.run_plan(PROJECT_ROOT, MATRIX)"
            manager = KernelManager(
                kernel_name="kaggle_cpu",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
            )
            client = NotebookClient(
                notebook, km=manager, timeout=1200, resources={"metadata": {"path": str(root)}}
            )
            env = {
                **os.environ,
                "PLANTDISEASE_CPU_NOTEBOOK_TEST": "1",
                "PLANTDISEASE_KAGGLE_INPUT": str(bundle.resolve()),
                "PLANTDISEASE_KAGGLE_WORKING": str(working),
                "PLANTDISEASE_PROJECT_ROOT": str(extracted),
                "PYTHONDONTWRITEBYTECODE": "1",
                "MPLCONFIGDIR": str(root / "matplotlib"),
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            try:
                client.execute(cwd=str(root), env=env)
            finally:
                if client.kc is not None:
                    client.kc.stop_channels()
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
            code = [c for c in notebook.cells if c.cell_type == "code"]
            assert [c.execution_count for c in code] == list(range(1, 12))
            assert [c.metadata.kaggle_step for c in code] == (
                notebook.metadata.kaggle_pipeline.ordered_steps
            )
            assert not any(o.output_type == "error" for c in code for o in c.outputs)
            output = "\n".join(
                f"CELL {c.execution_count}: {c.metadata.kaggle_step}\n"
                + "".join(o.get("text", "") for o in c.outputs)
                for c in code
            )
            assert "SKIPPED: exact FINAL_TEST_CONFIRMATION" in output
            calls = json.loads((extracted / "stub_launches.json").read_text())
            assert [c["resume"] for c in calls] == [False, True]
            assert len({c["run_id"] for c in calls}) == 1
            assert not (working / "runs/official_test_uses").exists()
            nbformat.write(notebook, reports / f"{preset}_executed.ipynb")  # type: ignore[no-untyped-call]
            (reports / f"{preset}_output.txt").write_text(output)
            result = {
                "preset": preset,
                "status": "PASS",
                "code_cells": len(code),
                "errors": 0,
                "optimizer_steps": 0,
                "official_test_used": False,
                "stub_launches": calls,
            }
            results.append(result)
            print(
                f"NBCLIENT {preset}: PASS; 11/11 cells; real archive/cache checks, "
                "3 tiny CPU forward batches; stubbed train/resume; 0 optimizer steps.",
                flush=True,
            )
    report = {
        "status": "PASS",
        "results": results,
        "real_checks": [
            "actual upload SHA256 and safe extraction",
            "all crop/composite hashes",
            "tiny CPU forward on real cached data",
            "one-preset run_suite",
            "CLI resume command construction",
            "validation fixture reporting/plots",
            "inert final test",
        ],
        "stubs": ["GPU/fp16", "training/checkpoints and saved validation predictions"],
        "not_tested": [
            "real GPU/fp16 throughput",
            "optimizer resume",
            "Kaggle service/network",
        ],
    }
    write_json(reports / "notebook_validation.json", report)
    return report
