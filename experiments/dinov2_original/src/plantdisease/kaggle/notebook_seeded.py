"""Build an import-only seed-enabled notebook without changing bundle v2 files."""

import copy
from pathlib import Path

import nbformat

SEED_SETTING = '''RUN_SEED = 42  # Set 43 or 44 for an independent field_mix training run.
if type(RUN_SEED) is not int or not 0 <= RUN_SEED < 2**31:
    raise ValueError("RUN_SEED must be an integer in [0, 2**31).")'''

SEED_CONFIG = '''# Training randomness changes; frozen data/cache generation seed stays unchanged.
import yaml

seeded_config = yaml.safe_load(CONFIG.read_text())
seeded_config["run"]["seed"] = RUN_SEED
CONFIG.write_text(yaml.safe_dump(seeded_config, sort_keys=False))
'''

SEED_PLAN = '''# A distinct suite per seed prevents suite.json collisions between runs.
MATRIX["seeds"] = [RUN_SEED]
MATRIX["suite_id"] += f"_seed{RUN_SEED}"
'''

SEED_RESULTS = '''# Bundle-v2 validation_outputs hardcodes _s42. Resolve this run explicitly.
import json

from plantdisease.training.config import load_config

SUITE_OUTPUT = colab_runtime.show_results(PROJECT_ROOT, MATRIX)
_, result_config = load_config(PROJECT_ROOT / MATRIX["training_config"])
result_root = PROJECT_ROOT / result_config["paths"]["output_root"]
result_run_id = f"{MATRIX['suite_id']}_{MATRIX['reference']}_s{RUN_SEED}"
result_run = result_root / result_run_id
result_history = json.loads((result_run / "history.json").read_text())
result_best = max(result_history, key=lambda row: row["plantdoc_val_macro_f1"])
result_path = result_run / f"epoch_{result_best['epoch']:03d}/metrics.json"
result_report = json.loads(result_path.read_text())
runtime.write_json(result_run / "best_validation_metrics.json", result_report)
print("Best-checkpoint validation metrics:", result_path)
print(json.dumps({k: result_report[k] for k in ["plantdoc_val", "plantvillage_val"]}, indent=2))
print("Same VAL used for checkpoint selection; optimistic. Official test unused.")'''


def seeded_notebook(template: Path):
    """Only settings, seed orchestration and results lookup differ from the template."""
    notebook = copy.deepcopy(nbformat.read(template, as_version=4))
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace(
                "Set DATASET_SLUG and RUN_PRESET", "Set DATASET_SLUG, RUN_PRESET and RUN_SEED"
            ).replace(
                "One preset, seed 42, scaler initial scale 1.0.",
                "One preset, RUN_SEED (default 42), scaler initial scale 1.0.",
            )
            continue
        step = cell.metadata.kaggle_step
        if step == "settings":
            anchor = 'DATASET_SLUG = "plantdisease-bundle-v2"'
            assert cell.source.count(anchor) == 1
            cell.source = cell.source.replace(anchor, SEED_SETTING + "\n" + anchor)
        elif step == "verify":
            anchor = "VERIFICATION = colab_runtime.verify_data("
            assert cell.source.count(anchor) == 1
            cell.source = cell.source.replace(anchor, SEED_CONFIG + anchor)
            anchor = "MATRIX = runtime.make_plan(PROJECT_ROOT, CONFIG, RUN_PRESET)"
            assert cell.source.count(anchor) == 1
            cell.source = cell.source.replace(anchor, anchor + "\n" + SEED_PLAN)
        elif step == "results":
            anchor = "SUITE_OUTPUT = runtime.validation_outputs(PROJECT_ROOT, MATRIX)"
            assert cell.source.count(anchor) == 1
            cell.source = cell.source.replace(anchor, SEED_RESULTS)
        cell.outputs = []
        cell.execution_count = None
        compile(cell.source, cell.id, "exec")
    nbformat.validate(notebook)
    return notebook


def build_notebook(path: Path, *, template: Path | None = None) -> None:
    """Refuse overwriting an existing notebook, including the original template."""
    if template is None:
        template = Path(__file__).resolve().parents[3] / "notebooks/kaggle_train.ipynb"
    notebook = seeded_notebook(template)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        nbformat.write(notebook, stream)
    print(f"Generated {path}: RUN_SEED=42, 11 code cells, no outputs.")
