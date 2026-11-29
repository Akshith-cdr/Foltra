"""Finalize the verified single model using existing CPU-only development pipelines."""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / "mplconfig")

import numpy as np
import onnx
import torch
from deployment_support import (
    OUTPUT,
    RUN,
    LocalBundle,
    new_json,
    ordered_ids_digest,
    verify_identity,
)
from plantdisease.data.datasets import CachedDataset
from plantdisease.data.records import sha256_file
from plantdisease.inference.runner import development_export
from plantdisease.training.metrics import bootstrap, metrics


def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main() -> None:
    start = time.monotonic()
    if (OUTPUT / "calibration").exists() or (OUTPUT / "export").exists():
        raise FileExistsError("Refusing existing final-model calibration/export destinations.")
    identity = verify_identity()
    new_json(OUTPUT / "identity.json", identity)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print("IDENTITY PASS; loading trusted checkpoint on CPU", flush=True)
    bundle = LocalBundle()
    assert all(parameter.device.type == "cpu" for parameter in bundle.model.parameters())
    assert not any(parameter.requires_grad for parameter in bundle.model.parameters())
    progress = {"objects": 0}

    def report_progress(_model: Any, args: Any, _result: Any) -> None:
        progress["objects"] += len(args[0])
        if progress["objects"] % 64 == 0 or progress["objects"] == 1580:
            elapsed = time.monotonic() - start
            print(
                f"CPU PlantDoc VAL {progress['objects']}/1580; elapsed {elapsed:.1f}s",
                flush=True,
            )

    hook = bundle.model.register_forward_hook(report_progress)
    artifact = bundle.calibrate(OUTPUT / "calibration", target=0.9, bins=15)
    hook.remove()
    assert artifact["val_objects"] == 1580 and artifact["val_sources"] == 447
    assert artifact["temperature"] > 0 and artifact["selection"]["target_met"]
    print(
        json.dumps(
            {
                "temperature": artifact["temperature"],
                "threshold": artifact["threshold"],
                "selection": {
                    k: v
                    for k, v in artifact["selection"].items()
                    if k != "accuracy_vs_coverage"
                },
                "before": {k: artifact["before"][k] for k in ["nll", "ece"]},
                "after": {k: artifact["after"][k] for k in ["nll", "ece"]},
            }
        ),
        flush=True,
    )
    with (OUTPUT / "calibration/val_logits.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    truth = [int(row["target"]) for row in predictions]
    predicted = [int(row["predicted"]) for row in predictions]
    sources = [row["source_id"] for row in predictions]
    result = metrics(truth, predicted)
    result["bootstrap"] = bootstrap(
        truth, predicted, sources, resamples=2000, seed=42, minimum=10
    )
    result["precision"] = "CPU fp32; recomputed inference, distinct from saved fp16 selection"
    result["objects"] = len(truth)
    result["sources"] = len(set(sources))
    new_json(OUTPUT / "validation_metrics_fp32.json", result)
    write_csv(
        OUTPUT / "accuracy_vs_coverage.csv", artifact["selection"]["accuracy_vs_coverage"]
    )
    support_rows = []
    for row in result["per_class"]:
        support_rows.append({**row, "class_name": bundle.release.classes[row["class_id"]]})
    write_csv(OUTPUT / "validation_per_class.csv", support_rows)
    with (RUN / "best_val_predictions.csv").open() as stream:
        native = {
            row["object_id"]: row
            for row in csv.DictReader(stream)
            if row["origin"] == "pd_train"
        }
    changes = [
        {
            "object_id": row["object_id"],
            "target": row["target"],
            "fp16_prediction": native[row["object_id"]]["prediction"],
            "fp32_prediction": row["predicted"],
        }
        for row in predictions
        if row["predicted"] != native[row["object_id"]]["prediction"]
    ]
    new_json(
        OUTPUT / "selection_vs_fp32.json",
        {"changes": changes, "changed_crops": len(changes), "cohort_objects": len(predictions)},
    )
    print("Exporting original selected weights, fp32 CPU, opset17", flush=True)
    export = development_export(
        bundle,
        OUTPUT / "export",
        {"opset": 17, "atol": 1e-4, "rtol": 1e-4, "warmup": 3, "repeats": 10},
    )
    graph = onnx.load(str(OUTPUT / "export/model.onnx"))
    graph_output = graph.graph.output[0].name
    producers = [node for node in graph.graph.node if graph_output in node.output]
    assert len(producers) == 1 and producers[0].op_type in {"Gemm", "Add", "MatMul"}
    assert len(graph.graph.input) == 1
    assert graph.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert graph.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    initializer_names = [value.name for value in graph.graph.initializer]
    initializer_types = sorted(set(value.data_type for value in graph.graph.initializer))
    assert onnx.TensorProto.FLOAT16 not in initializer_types
    assert not any("temperature" in name or "threshold" in name for name in initializer_names)
    assert not any("___" in value for node in graph.graph.node for value in node.output)
    semantics: dict[str, Any] = {
        "onnx_output": graph_output,
        "onnx_final_operator": producers[0].op_type,
        "onnx_opsets": {value.domain: value.version for value in graph.opset_import},
        "onnx_input": "preprocessed float32 NCHW [batch,3,224,224]",
        "onnx_output_shape": "float32 [batch,38] raw logits",
        "initializer_data_types": initializer_types,
        "temperature_threshold_or_labels_in_graph": False,
        "preprocessing_in_graph": False,
        "internal_attention_softmax_is_not_output_calibration": True,
    }
    if export["torchscript"]["status"] == "PASS":
        scripted = torch.jit.load(  # type: ignore[no-untyped-call]
            str(OUTPUT / "export/model.torchscript.pt"), map_location="cpu"
        )
        text = str(scripted.inlined_graph)
        semantics["torchscript_head_linear"] = "aten::linear" in text
        semantics["torchscript_scalar_temperature_buffer"] = any(
            "temperature" in name or "threshold" in name for name, _ in scripted.named_buffers()
        )
        semantics["torchscript_verification"] = "raw model compared with fp32 PyTorch logits"
    new_json(OUTPUT / "graph_semantics.json", semantics)
    dataset = CachedDataset(bundle.cfg, bundle.release, bundle.cache, "val")
    demo_rows = [row for row in dataset.rows if row["origin"] == "pd_train"][:3]
    new_json(
        OUTPUT / "runtime.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_threads": torch.get_num_threads(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "model_device": "cpu",
            "elapsed_seconds": time.monotonic() - start,
            "model_gradients_disabled": True,
        },
    )
    new_json(
        OUTPUT / "freeze.json",
        {
            **identity,
            "checkpoint_epoch": artifact["checkpoint_epoch"],
            "temperature": artifact["temperature"],
            "threshold": artifact["threshold"],
            "threshold_acceptance": "confidence >= threshold; uncertain otherwise",
            "target_accepted_accuracy": 0.9,
            "calibration_json_sha256": sha256_file(OUTPUT / "calibration/calibration.json"),
            "val_logits_sha256": sha256_file(OUTPUT / "calibration/val_logits.csv"),
            "val_ordered_objects_sha256": ordered_ids_digest(
                [row["object_id"] for row in predictions]
            ),
            "cache_recipe": artifact["cache"],
            "transforms": artifact["transforms"],
            "classes": artifact["classes"],
            "onnx_sha256": export["onnx"]["sha256"],
            "torchscript": export["torchscript"],
            "example_cache_rows": demo_rows,
            "local_cache": str(bundle.cache),
            "development_dataset_root": str(bundle.cfg.dataset),
            "optimistic_same_val": True,
            "official_test_run": False,
        },
    )
    print("CPU CALIBRATION AND EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
