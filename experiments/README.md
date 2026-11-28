# Experiments

| Folder | What is inside |
| --- | --- |
| `resnet18/` | Weeks 5–7: ResNet-18 baseline, robust augmentation, supervised domain adaptation (code, configs, results) |
| `dinov2_original/` | The original code of the final DINOv2 pipeline, kept as the reference for the simplified `src/` |

## How we got to the final model

| Model | Trained on | PlantDoc field accuracy |
| --- | --- | --- |
| ResNet-18 baseline | PlantVillage | 11.7% |
| ResNet-18 + robust augmentation | PlantVillage | 15.1% |
| ResNet-18 + supervised adaptation | 24 PlantVillage + 8 PlantDoc per batch | 51.4% (small, optimistic set) |
| **DINOv2 ViT-B/14, LP-FT** (final) | **24 PlantDoc + 8 PlantVillage per batch** | **74.9%** (official PlantDoc test, 447 crops) |

The PlantDoc numbers are not all measured on the same images, so read them as a trend, not a strict comparison.

Two ideas tried on the final model did not help, so they were dropped:
- **Compositing** (pasting PlantVillage leaves onto field backgrounds): −0.07 pp macro-F1, 95% CI [−1.40, +1.03].
- **Ensembling seeds**: +0.23 pp, CI [−0.94, +1.02].
