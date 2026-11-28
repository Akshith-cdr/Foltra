# ResNet-18 experiments (weeks 5–7)

Earlier experiments that led to the final DINOv2 model. All three share this code base.

| # | Experiment | Training data | What changed |
| --- | --- | --- | --- |
| 1 | Baseline | PlantVillage only | ImageNet ResNet-18, flip + 10° rotation |
| 2 | Robust augmentation | PlantVillage only | `field_style_v1`: random resized crop, colour jitter, blur, JPEG compression |
| 3 | Supervised adaptation | 24 PlantVillage + 8 PlantDoc per batch | Fine-tunes the week 6 model with labelled PlantDoc crops (12 mapped classes) |

All runs: 38 PlantVillage classes, fixed 38,013 / 8,146 / 8,146 split (`data/manifests`), batch 32, AdamW (lr 1e-3, weight decay 1e-4), 10 epochs, seed 42.

## Results

| Experiment | PlantVillage test (acc / macro-F1) | PlantDoc (acc / macro-F1) |
| --- | --- | --- |
| Baseline | 98.31% / 97.80% | 11.73% / 9.57% |
| Robust augmentation | 98.63% / 98.05% | 15.08% / 13.88% |
| Supervised adaptation | 98.42% / 98.21% | 51.40% / 56.58% (179 crops, 12 classes) |

Lab accuracy is near perfect in all three, but on field photos (PlantDoc) the PlantVillage-only models collapse. Augmentation alone barely helps; adding real field crops to every batch is what moves the number. That finding is the basis of the final model.

Caveats:
- The week 5 and week 6 PlantDoc numbers were read from notebook outputs; their original evaluation files were not kept.
- The week 7 PlantDoc number uses a small evaluation set (97 images), and that set was also looked at during development, so it is optimistic.

Saved results are in `results/01_baseline` and `results/03_supervised_adaptation`. The week 6 run kept only its checkpoint, so it has no results folder.

## Running

Run from this folder. The datasets are read from `../../Datasets` (see `configs/datasets.yaml`).

```bash
cd experiments/resnet18
python -m src.training.train_baseline                 # week 5
python -m src.training.train_robust_augmentation      # week 6
python -m src.training.train_supervised_adaptation    # week 7 (needs the week 6 checkpoint path in configs/supervised_adaptation.yaml)
python -m src.evaluation.evaluate --checkpoint <path/to/best.pt>
python -m src.evaluation.evaluate_plantdoc_external --config plantdoc_week7_external_evaluation
```

Add `--smoke` to a training command for a quick run on a few images. Extra dependency for this code: `scikit-learn`.

The trained ResNet-18 checkpoints (~134 MB each) are not included.
