"""Detect leaves, classify each one with the frozen classifier, aggregate.

Pipeline per image:
1. Decode ONCE with the classifier's own `read_rgb` (EXIF-oriented RGB). The
   same pixels go to the detector and the classifier, so boxes and crops share
   one coordinate frame. (Ultralytics' own file loader ignores EXIF rotation.)
2. YOLOv8n leaf detector (models/detector/leaf_yolov8n_best.pt), standard NMS,
   then containment suppression (removed boxes are reported, not hidden).
3. Every kept box goes to the existing `Predictor.predict(image, boxes=...)`,
   which crops via `prepare_image()` with the classifier's own margin /
   minimum-size / resize / JPEG recipe. Nothing here re-implements it.
4. The classifier's frozen calibrated threshold from calibration.json flags
   uncertain leaves; `aggregate.py` keeps those in an "unclear" bucket.
   Optional --crop restricts ranked labels while keeping full-model probabilities.

Classifier artifacts are loaded only after their SHA-256 matches
reports/final_model/freeze.json, same guard as reports/final_model/predict_example.py.

    python src/detect_and_classify.py IMAGE [IMAGE ...] --out-dir reports/detect_and_classify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plantdisease/src"))  # existing classifier package (unchanged)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from aggregate import aggregate, format_summary, is_healthy  # noqa: E402
from detector.postprocess import Detection, suppress_contained  # noqa: E402
from plantdisease.data.images import read_rgb  # noqa: E402
from plantdisease.inference.predict import Predictor  # noqa: E402

CLASSIFIER_DIR = ROOT / "FOLTRA_demo"
FREEZE = ROOT / "reports/final_model/freeze.json"
DETECTOR_WEIGHTS = ROOT / "models/detector/leaf_yolov8n_best.pt"

# Chosen on the val split in reports/detector/step5_threshold/ (see README there):
# F1 is flat (+-0.002) over 0.45-0.55; 0.50 is the precision-leaning end of the plateau
# whose predicted/labelled count ratio is ~0.96 (i.e. not inflating counts).
DETECTOR_CONF = 0.50
NMS_IOU = 0.70
CONTAINMENT = 0.85


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_classifier(bundle: Path = CLASSIFIER_DIR, freeze: Path = FREEZE) -> Predictor:
    calibration, graph = bundle / "calibration.json", bundle / "model.torchscript.pt"
    frozen = json.loads(freeze.read_text())
    if _sha256(calibration) != frozen["calibration_json_sha256"]:
        raise ValueError(f"{calibration} does not match the frozen calibration hash")
    if _sha256(graph) != frozen["torchscript"]["sha256"]:
        raise ValueError(f"{graph} does not match the frozen TorchScript hash")
    artifact = json.loads(calibration.read_text())
    model = torch.jit.load(str(graph), map_location="cpu")
    return Predictor(model, artifact["classes"], artifact["cache"], artifact["transforms"],
                     artifact["temperature"], artifact["threshold"])


def load_detector(weights: Path = DETECTOR_WEIGHTS):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.names != {0: "leaf"}:
        raise ValueError(f"unexpected detector classes {model.names}")
    return model


def detect(detector, rgb, conf: float, nms_iou: float, containment: float):
    r = detector.predict(rgb, conf=conf, iou=nms_iou, imgsz=640, device="cpu", verbose=False)[0]
    W, H = rgb.size
    dets, dropped_degenerate = [], 0
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            dropped_degenerate += 1
            continue
        dets.append(Detection((x1, y1, x2, y2), float(c)))
    kept, removed = suppress_contained(dets, containment)
    kept.sort(key=lambda d: (d.box[1], d.box[0]))  # stable reading order: top-to-bottom, left-to-right
    return kept, removed, len(dets), dropped_degenerate


def detect_and_classify(
    image_path: Path, detector, classifier: Predictor,
    conf: float = DETECTOR_CONF, nms_iou: float = NMS_IOU, containment: float = CONTAINMENT,
    *, crop: str | None = None,
) -> dict[str, Any]:
    rgb, orientation = read_rgb(image_path)
    kept, removed, after_nms, degenerate = detect(detector, rgb, conf, nms_iou, containment)
    preds = classifier.predict(rgb, boxes=[list(d.box) for d in kept], crop=crop)
    leaves = []
    for i, (det, pred) in enumerate(zip(kept, preds, strict=True)):
        top = pred["top3"][0]
        leaves.append({
            "leaf_id": i,
            "box_xyxy": [round(v, 1) for v in det.box],
            "detector_confidence": round(det.confidence, 4),
            "label": top["label"],
            "probability": top["probability"],
            "uncertain": pred["uncertain"],
            "status": "unclear" if pred["uncertain"] else ("healthy" if is_healthy(top["label"]) else "diseased"),
            "top3": pred["top3"],
        })
    return {
        "image": str(image_path),
        "image_size_exif_oriented": list(rgb.size),
        "exif_orientation": orientation,
        "detector": {
            "weights": str(DETECTOR_WEIGHTS.relative_to(ROOT)),
            "confidence_threshold": conf, "nms_iou": nms_iou, "containment_threshold": containment,
            "boxes_after_nms": after_nms, "dropped_degenerate": degenerate,
            "removed_by_containment": [
                {"box_xyxy": [round(v, 1) for v in d.box], "confidence": round(d.confidence, 4),
                 "inside_box_xyxy": [round(v, 1) for v in k.box], "kept_confidence": round(k.confidence, 4)}
                for d, k in removed
            ],
        },
        "classifier": {"bundle": str(CLASSIFIER_DIR.relative_to(ROOT)),
                       "threshold": classifier.threshold, "temperature": classifier.temperature,
                       **({"crop": crop} if crop is not None else {})},
        "leaves": leaves,
        "summary": aggregate(leaves, classifier.threshold),
    }


STATUS_COLOR = {"healthy": "#2ca02c", "diseased": "#d62728", "unclear": "#7f7f7f"}


def draw(result: dict[str, Any], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    rgb, _ = read_rgb(Path(result["image"]))
    W, H = rgb.size
    fig, ax = plt.subplots(figsize=(10, 10 * H / W + 0.8))
    ax.imshow(rgb)
    for d in result["detector"]["removed_by_containment"]:
        x1, y1, x2, y2 = d["box_xyxy"]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="yellow", lw=1, ls=":"))
    for leaf in result["leaves"]:
        x1, y1, x2, y2 = leaf["box_xyxy"]
        col = STATUS_COLOR[leaf["status"]]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=2.5))
        name = leaf["label"].replace("___", ": ").replace("_", " ")
        tag = f"#{leaf['leaf_id']} {name} {leaf['probability']:.2f}" + (" (UNCLEAR)" if leaf["uncertain"] else "")
        ax.text(x1 + 2, y1 + 2, tag, color="white", fontsize=7, va="top",
                bbox=dict(fc=col, alpha=0.85, pad=1, lw=0))
    s = result["summary"]
    ax.set_title(f"{Path(result['image']).name} | leaves {s['total_leaves']}: healthy {s['healthy']}, "
                 f"diseased {s['diseased']}, unclear {s['unclear']}\n"
                 "green=healthy  red=diseased  grey=unclear (<threshold)  yellow dotted=removed by containment",
                 fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports/detect_and_classify")
    ap.add_argument("--conf", type=float, default=DETECTOR_CONF)
    ap.add_argument("--containment", type=float, default=CONTAINMENT)
    ap.add_argument("--crop", help="Restrict labels to a classifier crop name, e.g. Potato (case-insensitive).")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detector, classifier = load_detector(), load_classifier()
    for img in args.images:
        result = detect_and_classify(
            img, detector, classifier, conf=args.conf, containment=args.containment, crop=args.crop,
        )
        stem = img.stem[:80]
        (args.out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        draw(result, args.out_dir / f"{stem}.png")
        print(f"\n=== {img.name}")
        for leaf in result["leaves"]:
            print(f"  #{leaf['leaf_id']:<2} det {leaf['detector_confidence']:.2f}  {leaf['status']:<8} "
                  f"{leaf['label']} ({leaf['probability']:.3f})")
        if result["detector"]["removed_by_containment"]:
            print(f"  [containment removed {len(result['detector']['removed_by_containment'])} box(es)]")
        print(format_summary(result["summary"]))


if __name__ == "__main__":
    main()
