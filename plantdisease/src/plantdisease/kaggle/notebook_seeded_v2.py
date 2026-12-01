"""Generate a new seeded notebook retaining native best-checkpoint VAL vectors."""

import csv
import inspect
from pathlib import Path
from types import SimpleNamespace

import nbformat

from plantdisease.kaggle import runtime
from plantdisease.kaggle.val_vectors import _save_best_pd_vectors, _sha256_file


def _run_plan_with_full_val(project, matrix):
    """Preserve the original plan/launcher, changing only its compact-output flag."""
    _, raw = runtime.load_config(Path(project) / matrix["training_config"])
    root = Path(project) / raw["paths"]["output_root"]
    for seed in matrix["seeds"]:
        for preset in matrix["presets"]:
            run = root / f"{matrix['suite_id']}_{preset}_s{seed}"
            saved = run / "best_val_predictions.csv"
            if saved.exists():
                with saved.open(newline="") as stream:
                    fields = set(csv.DictReader(stream).fieldnames or [])
                if not {"logits", "probabilities"} <= fields:
                    raise ValueError(
                        "Existing selected best predictions are compact. This notebook cannot "
                        "recover their missing vectors without checkpoint inference. Preserve "
                        "that run; use a clean session for a future run with this notebook."
                    )
    original_launcher = runtime.subprocess

    def launch(command, *args, **kwargs):
        if command.count("--compact-outputs") != 1:
            raise RuntimeError("Unexpected bundle-v2 training command; output policy not applied.")
        full_command = [item for item in command if item != "--compact-outputs"]
        return original_launcher.run(full_command, *args, **kwargs)

    runtime.subprocess = SimpleNamespace(run=launch)
    try:
        return runtime.run_plan(project, matrix)
    finally:
        runtime.subprocess = original_launcher


def vector_notebook(template: Path):
    notebook = nbformat.read(template, as_version=4)
    payload = "\n".join(
        [
            "import csv, hashlib, io, json, math",
            "from pathlib import Path",
            "from types import SimpleNamespace",
            "",
            inspect.getsource(_sha256_file),
            inspect.getsource(_save_best_pd_vectors),
            inspect.getsource(_run_plan_with_full_val),
        ]
    )
    for cell in notebook.cells:
        if cell.cell_type == "code":
            step = cell.metadata.kaggle_step
            if step == "train":
                anchor = "COMPARISON = runtime.run_plan(PROJECT_ROOT, MATRIX)"
                assert cell.source.count(anchor) == 1
                cell.source = payload + "\n\n" + cell.source.replace(
                    anchor, "COMPARISON = _run_plan_with_full_val(PROJECT_ROOT, MATRIX)"
                ).replace(
                    "Saved: last.pt/best.pt and compact validation metrics/provenance.",
                    "Saved: last.pt/best.pt and full native best/last VAL logits/probabilities.",
                )
            if step == "results":
                anchor = 'display(Image(filename=str(SUITE_OUTPUT / "curves.png")))'
                assert cell.source.count(anchor) == 1
                cell.source = cell.source.replace(
                    anchor,
                    "PD_VECTOR_METADATA = _save_best_pd_vectors(PROJECT_ROOT, result_run)\n"
                    + anchor,
                )
            cell.execution_count = None
            cell.outputs = []
            compile(cell.source, cell.id, "exec")
        elif cell.id == "note-train":
            cell.source += (
                "\n\nRetains full native best/last validation vectors. Existing compact best "
                "outputs cannot be resumed into a guaranteed full-vector best export."
            )
        elif cell.id == "note-results":
            cell.source += (
                "\n\nAlso saves best_plantdoc_val_vectors.csv (1,580 crops) and its "
                "class-order/checkpoint metadata JSON, using saved predictions only."
            )
    nbformat.validate(notebook)
    return notebook


def build_notebook(path: Path, *, template: Path | None = None) -> None:
    if template is None:
        template = Path(__file__).resolve().parents[3] / "notebooks/kaggle_train_seeded.ipynb"
    notebook = vector_notebook(template)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        nbformat.write(notebook, stream)
    print(f"Generated {path}: unchanged seed/config/run identity; full best VAL vectors.")
