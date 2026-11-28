"""Predict the disease for one leaf photo.

python -m src.predict --image leaf.jpg
python -m src.predict --image field.jpg --box 120 80 420 360
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src.calibrate import probabilities
from src.model import load_model
from src.transforms import prepare_image
from src.utils import load_classes, load_config


class Predictor:
    def __init__(self, config="configs/config.yaml", checkpoint="models/best.pt",
                 calibration="models/calibration.json", device="cpu"):
        self.cfg = load_config(config)
        self.classes = load_classes(self.cfg["data"]["label_map"])
        calib = json.loads(Path(calibration).read_text())
        self.temperature, self.threshold = calib["temperature"], calib["threshold"]
        self.device = torch.device(device)
        self.model = load_model(self.cfg["model"], checkpoint, self.device)

    @torch.no_grad()
    def __call__(self, image, box=None, top=3):
        x = prepare_image(image, self.cfg["crops"], self.cfg["augment"]["size"], box)
        probs = probabilities(self.model(x.unsqueeze(0).to(self.device)).cpu(), self.temperature)[0]
        scores, ids = probs.topk(top)
        return {
            "top": [{"label": self.classes[int(i)], "probability": float(p)} for p, i in zip(scores, ids)],
            "uncertain": float(scores[0]) < self.threshold,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--calibration", default="models/calibration.json")
    args = parser.parse_args()

    predictor = Predictor(checkpoint=args.checkpoint, calibration=args.calibration)
    result = predictor(Image.open(args.image), args.box)
    for item in result["top"]:
        print(f"{item['label']:<55} {item['probability'] * 100:5.1f}%")
    if result["uncertain"]:
        print("Low confidence: treat the top prediction as a guess.")


if __name__ == "__main__":
    main()
