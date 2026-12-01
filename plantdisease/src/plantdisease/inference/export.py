"""FP32 CPU exports verified on caller-supplied development images."""

import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_json


def latency(
    call: Callable[[Tensor], Tensor], batch: Tensor, warmup: int, repeats: int
) -> dict[str, Any]:
    if warmup < 1 or repeats < 1:
        raise ValueError("Positive warmup and repetition counts required.")
    with torch.inference_mode():
        for _ in range(warmup):
            call(batch)
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            call(batch)
            elapsed.append(1000 * (time.perf_counter() - start))
    return {
        "median_ms_per_batch": float(np.median(elapsed)),
        "p95_ms_per_batch": float(np.quantile(elapsed, 0.95)),
        "median_ms_per_image": float(np.median(elapsed) / len(batch)),
        "batch_size": len(batch),
        "warmup": warmup,
        "repeats": repeats,
        "includes": "CPU inference and runtime tensor bridge; excludes image preprocessing",
    }


def compare(expected: Tensor, actual: Tensor, atol: float, rtol: float) -> dict[str, Any]:
    if expected.shape != actual.shape or not bool(torch.isfinite(actual).all()):
        raise DataError("Export output shape/nonfinite mismatch.")
    max_error = float((expected - actual).abs().max())
    close = bool(torch.allclose(expected, actual, atol=atol, rtol=rtol))
    top3 = bool(torch.equal(expected.topk(3).indices, actual.topk(3).indices))
    if not close or not top3:
        raise DataError(f"Export mismatch: max_abs={max_error}, close={close}, top3={top3}")
    return {
        "max_absolute_error": max_error,
        "logits_allclose": close,
        "ordered_top3_agree": top3,
        "atol": atol,
        "rtol": rtol,
    }


def export_model(
    model: nn.Module,
    batch: Tensor,
    output: Path,
    *,
    opset: int = 17,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort  # type: ignore[import-untyped]

    if opset < 14 or batch.ndim != 4 or len(batch) < 1 or atol <= 0 or rtol < 0:
        raise ValueError("Export requires opset>=14, nonempty NCHW and valid tolerances.")
    output.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    batch = batch.detach().cpu().float()
    # Disable fused attention for portable, inspectable ops and trace parity.
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = False  # type: ignore[assignment]
    with torch.inference_mode():
        expected = model(batch)
        report: dict[str, Any] = {
            "precision": "fp32",
            "input_shape": list(batch.shape),
            "dynamic_dimension": "batch only; spatial input fixed at 224 for production",
            "opset": opset,
            "torch": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime": ort.__version__,
            "cpu_threads": torch.get_num_threads(),
            "pytorch_latency": latency(model, batch, warmup, repeats),
        }
        path = output / "model.onnx"
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            # Explicit legacy exporter avoids an implicit onnxscript dependency.
            torch.onnx.export(
                model,
                (batch[:1],),
                str(path),
                opset_version=opset,
                input_names=["image"],
                output_names=["logits"],
                dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                dynamo=False,
                external_data=False,
            )
        onnx.checker.check_model(str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

        def onnx_call(x: Tensor) -> Tensor:
            return torch.from_numpy(session.run(["logits"], {"image": x.numpy()})[0])

        report["onnx"] = {
            "status": "PASS",
            **compare(expected, onnx_call(batch), atol, rtol),
            "batch_one": compare(expected[:1], onnx_call(batch[:1]), atol, rtol),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "latency": latency(onnx_call, batch, warmup, repeats),
            "warnings": sorted({str(w.message) for w in captured}),
        }
        try:
            with warnings.catch_warnings(record=True) as traced_warnings:
                warnings.simplefilter("always")
                scripted = torch.jit.trace(  # type: ignore[no-untyped-call]
                    model, batch[:1], check_trace=True
                )
            script_path = output / "model.torchscript.pt"
            torch.jit.save(scripted, str(script_path))  # type: ignore[no-untyped-call]
            reloaded = torch.jit.load(str(script_path)).eval()  # type: ignore[no-untyped-call]
            report["torchscript"] = {
                "status": "PASS",
                **compare(expected, reloaded(batch), atol, rtol),
                "batch_one": compare(expected[:1], reloaded(batch[:1]), atol, rtol),
                "bytes": script_path.stat().st_size,
                "sha256": sha256_file(script_path),
                "latency": latency(reloaded, batch, warmup, repeats),
                "method": "torch.jit.trace; fixed spatial size, variable batch tested",
                "warnings": sorted({str(w.message) for w in traced_warnings}),
            }
        except Exception as exc:
            report["torchscript"] = {
                "status": "FAILED_ATTEMPT",
                "error": f"{type(exc).__name__}: {exc}",
            }
    write_json(output / "export.json", report)
    return report
