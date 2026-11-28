"""Export the trained model to ONNX and TorchScript (raw logits, apply temperature outside).

python -m src.export
"""

import argparse
from pathlib import Path

import torch

from src.model import load_model
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--output", default="models")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = load_model(cfg["model"], args.checkpoint)
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            setattr(module, "fused_attn", False)
    out = Path(args.output)
    example = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        expected = model(example)
        torch.jit.save(torch.jit.trace(model, example[:1]), str(out / "model.torchscript.pt"))
        reloaded = torch.jit.load(str(out / "model.torchscript.pt"))
        print("TorchScript max difference:", float((reloaded(example) - expected).abs().max()))

        try:
            import onnxruntime as ort
        except ImportError:
            print("onnx / onnxruntime not installed, skipping ONNX export")
            return
        torch.onnx.export(model, (example[:1],), str(out / "model.onnx"), opset_version=17,
                          input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
        session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
        onnx_out = torch.from_numpy(session.run(["logits"], {"image": example.numpy()})[0])
        print("ONNX max difference:", float((onnx_out - expected).abs().max()))


if __name__ == "__main__":
    main()
