import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import detect_and_classify as pipeline  # noqa: E402
from plantdisease.inference import predict  # noqa: E402


class FixedLogits(torch.nn.Module):
    def forward(self, _image):
        return torch.tensor([[5.0, 2.0, 4.0, 1.0, 3.0]])


def test_crop_flag_ranks_only_eligible_labels_with_full_probabilities(monkeypatch, tmp_path):
    classes = [
        "Tomato___Late_blight", "Potato___Late_blight", "Tomato___healthy",
        "Potato___healthy", "Tomato___Early_blight",
    ]
    classifier = predict.Predictor(FixedLogits(), classes, {}, {}, 0.8, 0.65)
    image = Image.new("RGB", (10, 10))
    monkeypatch.setattr(predict, "prepare_image", lambda *_: torch.zeros(3, 2, 2))
    monkeypatch.setattr(pipeline, "load_classifier", lambda: classifier)
    monkeypatch.setattr(pipeline, "load_detector", lambda: object())
    monkeypatch.setattr(pipeline, "read_rgb", lambda _: (image, 1))
    detection = pipeline.Detection((1.0, 1.0, 5.0, 5.0), 0.9)
    monkeypatch.setattr(pipeline, "detect", lambda *_: ([detection], [], 1, 0))
    monkeypatch.setattr(pipeline, "draw", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "detect_and_classify.py", "leaf.jpg", "--out-dir", str(tmp_path), "--crop", "potato",
    ])

    pipeline.main()

    result = json.loads((tmp_path / "leaf.json").read_text())
    assert result["classifier"]["crop"] == "potato"
    leaf = result["leaves"][0]
    full_probs = predict.probabilities(FixedLogits()(None), classifier.temperature)[0]
    assert full_probs[1] / (full_probs[1] + full_probs[3]) > classifier.threshold
    assert [entry["class_id"] for entry in leaf["top3"]] == [1, 3]
    assert [entry["label"] for entry in leaf["top3"]] == [classes[1], classes[3]]
    assert [entry["probability"] for entry in leaf["top3"]] == [float(full_probs[1]), float(full_probs[3])]
    assert leaf["label"] == classes[1]
    assert leaf["probability"] == float(full_probs[1])
    assert leaf["status"] == "unclear"
    assert result["summary"]["unclear"] == 1

    unrestricted = pipeline.detect_and_classify(Path("leaf.jpg"), object(), classifier)
    assert [entry["class_id"] for entry in unrestricted["leaves"][0]["top3"]] == [0, 2, 4]
    assert unrestricted["summary"]["diseased_by_label"] == {"Late_blight": 1}
    with pytest.raises(ValueError, match="Unknown crop"):
        classifier.predict(image, boxes=[], crop="unknown")
