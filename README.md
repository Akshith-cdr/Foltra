# FOLTRA — Plant disease classification on real field photos

## Problem statement

Most plant-disease models are trained on PlantVillage: one detached leaf on a plain grey background, under studio lighting. They score ~99% on PlantVillage and then fail on real photos taken in a field, with clutter, several leaves, shadows and blur. Our own ResNet-18 baseline reached 98.3% on PlantVillage but only **11.7% on PlantDoc** field images.

The goal of this project is a leaf-disease classifier that works on **field photos (PlantDoc)** across the **38 PlantVillage classes** (14 crops), with confidence scores that can be trusted.

## What we implemented

1. **Label mapping.** PlantDoc's 29 disease labels are mapped onto the 38 PlantVillage classes (`data/label_map.json`). Each mapping is marked as direct (`D`), assumed healthy (`H?`) or broad-to-narrow (`S?`).
2. **Leak-free splits.** Duplicate and near-duplicate images (byte hashes, perceptual hashes, ORB matching) are grouped and kept on one side of the split. Train/val images that resemble any official test image are removed. The frozen result is in `data/splits/`:
   - Train: 50,006 crops (6,541 PlantDoc + 43,465 PlantVillage)
   - Validation: 12,420 crops (1,580 PlantDoc from 447 images + 10,840 PlantVillage)
3. **Leaf crops.** Each annotated PlantDoc leaf is cropped with a 5% margin (at least 32 px), resized to a 256 px short side and saved as JPEG (`src/prepare_data.py`). PlantVillage images are used whole.
4. **Model.** DINOv2 ViT-B/14 (self-supervised, LVD-142M), run at 224 px with a new 38-class head (`src/model.py`).
5. **Linear probe, then fine-tune (LP-FT).**
   - 3 epochs train only the head on frozen features.
   - 12 epochs fine-tune everything, with layer-wise learning-rate decay (head 1e-3; backbone 1e-5, ×0.75 per layer going down).
   - Label smoothing 0.1, CutMix, gradient clipping 1.0, fp16 on a T4.
6. **Domain-mixed batches.** Every batch of 32 has exactly **24 PlantDoc field crops + 8 PlantVillage crops** (`src/sampler.py`). PlantDoc is only 13% of the training data, so a normal shuffled loader would show the model about 4 field crops per batch. Within each domain, the sampler draws a class first, then a source image, then a leaf.
7. **Model selection on field data.** The checkpoint is chosen by PlantDoc validation macro-F1, not PlantVillage validation macro-F1, which reaches ~97.6% and says little about field performance.
8. **Calibration.**
   - Temperature scaling, fitted on PlantDoc validation: T = 0.798.
   - An "uncertain" threshold (0.66) that keeps 90% accuracy on the predictions it accepts (`src/calibrate.py`).
9. **One official test.** The PlantDoc test set was used exactly once, after the model, temperature and threshold were frozen.

## Results

Official PlantDoc test set: 447 leaf crops from 231 images, run once. The 95% intervals come from resampling source images.

| Metric | Value |
| --- | --- |
| Accuracy | **74.9%** [68.5, 81.3] |
| Macro-F1, over the 27 classes present in the test set | **73.2%** [67.2, 77.7] |
| Macro-F1, over all 38 classes (absent classes count as 0) | 52.0% [47.7, 55.2] |
| Calibration error (ECE), after temperature scaling | 8.1% |

The gap between the two F1 numbers is entirely the 11 classes that have no test images: 73.18% × 27/38 = 51.99%.

PlantDoc validation (1,580 crops):

| Metric | Value |
| --- | --- |
| Accuracy | 79.7% |
| Macro-F1, classes with ≥ 10 crops | 74.9% |
| ECE | 6.9% → 2.4% after calibration |

Progress compared with the earlier experiments (see `experiments/`):

| Model | PlantDoc accuracy |
| --- | --- |
| ResNet-18, PlantVillage only | 11.7% |
| ResNet-18 + robust augmentation | 15.1% |
| ResNet-18 + 8 PlantDoc crops per batch | 51.4% |
| **DINOv2 LP-FT + 24 PlantDoc crops per batch** | **74.9%** |

The weakest classes are look-alike lesions on the same crop: potato early vs late blight, and tomato bacterial spot vs septoria leaf spot.

Result files: `results/test/`, `results/validation/`, `results/calibration/`, `results/training/history.json`.

## Repository structure

```
├── configs/config.yaml      all settings
├── data/
│   ├── label_map.json       38 classes + PlantDoc label mapping
│   └── splits/              frozen train / val crops and the list of test images
├── src/
│   ├── prepare_data.py      crop leaves from the raw datasets
│   ├── datasets.py          crop dataset
│   ├── transforms.py        augmentations, CutMix, inference preprocessing
│   ├── sampler.py           24 PlantDoc + 8 PlantVillage batches
│   ├── model.py             DINOv2, LP-FT phases, layer-wise LR, schedule
│   ├── train.py             training loop
│   ├── evaluate.py          metrics and bootstrap intervals
│   ├── calibrate.py         temperature scaling and uncertainty threshold
│   ├── export.py            ONNX / TorchScript export
│   └── predict.py           predict one image
├── models/                  best.pt (trained weights) and calibration.json
├── results/                 test, validation, calibration and training results
├── notebooks/               Colab / Kaggle training and demo notebooks
└── experiments/             earlier ResNet-18 experiments and the original pipeline code
```

## Steps to reproduce

**1. Install**

```bash
pip install -r requirements.txt
```

**2. Get the datasets** and place them like this:

```
Datasets/
├── plantvillage/color/<38 class folders>/
└── plantdoc/{train,test}/{img,ann}/
```

- **PlantVillage:** the colour version (folders named like `Apple___Apple_scab`).
- **PlantDoc:** the version with `img/` and `ann/` folders and one JSON annotation per image (Supervisely format, e.g. from DatasetNinja).

The split files refer to images by their path, so the file names must match the original datasets.

**3. Crop the leaves**

```bash
python -m src.prepare_data --split train
python -m src.prepare_data --split val
```

**4. Train** (about 50 minutes on a T4 GPU)

```bash
python -m src.train
```

To resume an interrupted run, add `--resume runs/dinov2_field_mix/last.pt`.

**5. Calibrate and evaluate**

```bash
cp runs/dinov2_field_mix/best.pt models/best.pt
python -m src.calibrate
python -m src.evaluate --split val
python -m src.prepare_data --split test
python -m src.evaluate --split test
```

**6. Predict a single photo**

```bash
python -m src.predict --image leaf.jpg
python -m src.predict --image field.jpg --box 120 80 420 360   # a leaf inside a bigger photo
```

To train on Colab or Kaggle instead, see `notebooks/README.md`.

**Trained model.** `models/best.pt` (343 MB) is too large for a normal git push. Download it from the repository's Releases page and put it in `models/`. `models/calibration.json` is already in the repo.

## Future work

- **Leaf detection.** The classifier needs a leaf crop. Pairing it with a leaf detector would make it work on raw field photos.
- **Look-alike diseases.** Potato early vs late blight and tomato bacterial spot vs septoria cause most of the errors. More field examples or higher input resolution may help.
- **Missing field data.** 11 classes have no PlantDoc test images, and 9 have no PlantDoc training images at all, so their field accuracy is unknown.
- **A fair baseline.** Train a PlantVillage-only DINOv2 model with the same budget, to measure exactly how much the 24:8 batch mix contributes.
- **Label noise.** Re-check the uncertain `H?` / `S?` label mappings with an expert.
- **An independent test set.** The PlantDoc test set has now been used. A new set of field photos is needed for any future comparison.
- **Lighter deployment.** Distil or quantise the model for mobile use, and track disease progression over time.
