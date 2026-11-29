# Original DINOv2 pipeline

This is the code that actually trained, calibrated and tested the final model (`colab_v2_field_mix_s42`). The simplified code in the top-level `src/` follows the same recipe and was checked against it:

- identical crops;
- identical sampler batches, transforms and CutMix;
- the same optimizer groups;
- the same validation logits from `models/best.pt`.

It is kept for reference. Use the top-level `src/` to run anything.

The original pipeline adds a lot of bookkeeping around the same recipe:

| Stage | What it does |
| --- | --- |
| A | Hashes every image, finds duplicates, removes train/val images that resemble test images, and builds a grouped split |
| B | Builds the crop cache |
| C | Trains, with exact resume and out-of-memory recovery |
| D | Calibration, export and the guarded one-time test |
| E | Colab/Kaggle bundles |

| Path | Contents |
| --- | --- |
| `src/plantdisease/data/` | label map, Stage A split, crop cache, dataset, sampler, augmentations |
| `src/plantdisease/training/` | model, LP-FT loop, metrics, checkpoints |
| `src/plantdisease/inference/` | calibration, export, prediction, one-shot official test, ablations |
| `src/plantdisease/colab/`, `kaggle/` | notebook bundles for remote training |
| `configs/` | `stage_c.yaml` holds the training settings; `label_map_v1.json` is the 38-class map |
| `scripts/finalize_cpu.py` | refit calibration on CPU and export the selected checkpoint |
| `scripts/future_final_test.py` | the launcher used for the single official test run |
| `scripts/deployment_support.py` | loads the selected run with identity checks |

Training command used: `python -m plantdisease.training.runner train --preset field_mix` (Colab T4, fp16, about 50 minutes).
