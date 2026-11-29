# Notebooks

| Notebook | What it does |
| --- | --- |
| `train.ipynb` | Full pipeline on Colab or Kaggle: crops → training → calibration → evaluation |
| `demo.ipynb` | Upload a leaf photo and get the predicted disease with a calibrated confidence |

## Training on Google Colab

1. Upload the `Datasets` folder (layout below) to Google Drive.
2. Open `notebooks/train.ipynb` in Colab and pick **Runtime → Change runtime type → T4 GPU**.
3. In the first code cell, keep the GitHub clone or set `ZIP_PATH` to a zip of this project on Drive.
4. In the datasets cell, set `DATASETS` to your Drive path, e.g. `/content/drive/MyDrive/Datasets`.
5. Run all cells. Cropping takes ~10 minutes, training ~50 minutes on a T4.
6. The last cell copies `models/`, `results/` and the training history back to Drive.

If Colab disconnects, run the training cell again with `--resume runs/dinov2_field_mix/last.pt`.

## Training on Kaggle

1. Create a Kaggle dataset containing the `Datasets` folder, and add it to the notebook as an input.
2. Turn on a GPU accelerator and internet access (needed to clone the repo and download DINOv2 weights).
3. Set `DATASETS` to the input path, e.g. `/kaggle/input/<your-dataset>/Datasets`, and `SAVE_TO` to `/kaggle/working/outputs`.
4. Run all cells.

## Demo

1. Put `best.pt` and `calibration.json` in a folder (in the repo's `models/`, or on Drive).
2. Open `notebooks/demo.ipynb`, set `MODEL_DIR` if they are on Drive, and run all cells.
3. Upload a close-up photo of a single leaf.

## Dataset layout

```
Datasets/
├── plantvillage/color/<38 class folders>/*.jpg
└── plantdoc/
    ├── train/img/*.jpg   train/ann/*.json
    └── test/img/*.jpg    test/ann/*.json
```
