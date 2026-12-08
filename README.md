# Image2GPS

CIS5190 final project. Predict a camera's latitude and longitude from a Penn walkway photograph.

## Current leaderboard packages

The 395-reference MegaLoc package scored **36.34 m** on the official hidden set. The newest package, **coverage-471**, lowered mean error from 61.50 to 48.66 m on three further capture dates and raised it from 43.89 to 45.19 m on the historical 76-photo comparison with reduced galleries. Its leaderboard score is pending. [Model packages and reproduction](models/README.md).

The team report materials trace the model choices, controlled comparisons, GPS-cleaning experiments and trade-offs across dates. [Detailed Chinese retrospective](report/model-selection.zh.md) · [English LaTeX passages](report/model-selection.tex) · [Comparison figure](report/coverage-results.png) · [Aggregate results](report/experiment-results.json).

## Earlier ResNet and DINOv2 ensemble

The earlier two-encoder ensemble averaged **49.38 m** on 76 locally held-out photos versus **103.77 m** for the course checkpoint. Its validation score was **53.65 m** on a separate 73 photos. The scoring metric is mean Haversine distance. The instructions below reproduce that earlier ensemble and prepare the shared dataset.

## Set up

Use Python 3.10 and run commands from the repository root. Training was tested on Linux/WSL with an RTX 4070 Ti, PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. Install a torch/torchvision pair suited to your platform. The published CPU package was checked with PyTorch 2.9.1 and torchvision 0.24.1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For a CPU-only 2.9.1 evaluation environment, substitute `torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu` in the torch installation command.

## Train from the shared splits

1. Download `train.zip`, `validation.zip` and `test.zip` from the team's [Hugging Face Dataset](https://huggingface.co/datasets/GGBond123123/Image2GPS) into `data/hub/`. Keep archives zipped. A team member can also supply the same upload files directly.
2. From the **course starter package**, place its ten photos and `metadata.csv` in `course/train/`. Place the instructor's `model.pth` in `course/baseline/`. You may set `IMAGE2GPS_BASELINE` to its absolute path instead. The original starter directory layout is also recognized for baseline weights.
3. Run the following commands. The imported train/validation/test counts should be **322 / 73 / 76**. The first count includes the ten starter images. The supplementary ZIP belongs to the later sensitivity experiment.

```bash
python prepare_dataset.py --archives data/hub --course-csv course/train/metadata.csv
curl -fL --retry 2 https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o experiment/dinov2_vits14_pretrain.pth
python train_gps.py
python train_place.py
python select_ensemble.py
python eval_project_a.py --model submission/model.py --preprocess submission/preprocess.py --weights submission/model.pth --csv experiment/test.csv --batch-size 16
```

The first trainer fine-tunes the course ResNet and selects its readout on validation. The next fits a kernel and neighbor predictor on DINOv2 features. The last checks an equal blend before writing the final entry point and checkpoint to `submission/`. These commands regenerate model.py and model.pth according to your own validation results. The DINOv2 input checkpoint SHA-256 is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.

## Evaluate an existing trained package

Use the matching trained `model.pth` from the team or generate one with the steps above. For the reported ensemble, the checkpoint SHA-256 is `d7135d76f031a6759bfab8bd860449bcc62616c1da94099f0c0cc749315b6689`. Place it next to the tracked `submission/model.py` and `submission/preprocess.py`. Use the evaluator command above. For the official leaderboard, upload those three files with the team's six-digit Group ID and alias. All inference parameters are loaded from the checkpoint.

## Rebuild the geographic split and diagnostics from original archives

The shared ZIPs already preserve the original partition and support the selected-model pipeline above. For capture-group supervision, original timestamps, headings and detailed diagnostics, use a separate checkout with the original seven collection ZIPs under `图片/`, the original `train-*/train/` starter layout and the original baseline folder. Folder names and archive IDs follow the course/team downloads.

```bash
python prepare_photos.py
python split_locations.py
# Fetch the DINOv2 checkpoint as above, then:
python train_gps.py
python train_place.py
python tune_place.py
python select_ensemble.py
python evaluate_final.py
python plot_results.py
```

The baseline folder must contain the supplied `model.py`, `preprocess.py` and `model.pth` for the paired course evaluator. The distributed baseline can request torchvision's ImageNet initialization on its first run. The selected ensemble itself is offline at inference. The raw workflow adds group, bearing and brightness fields used by `tune_place.py`, `evaluate_final.py` and `plot_results.py`. The fixed-seed grouping keeps nearby photos together across train, validation and local test.

## Additional phone-GPS experiment

The later batch had 101 eligible photos across four in-area fixes, with uncertain per-photo accuracy. The selected 423-photo training candidate reached 53.71 m on validation and 55.85 m on the reused local test. To replicate the audit, first finish the primary raw workflow. Keep the original 060352, 180813 and 211213 Drive ZIPs in `图片/`; the experimental script compares old and new files. In Linux/WSL:

```bash
python training_211213/prepare_new.py
cd training_211213
python train_gps.py
python train_place.py
python select_ensemble.py
python weak_label_fit.py
python compare.py
```

This run writes its own experiment and submission directories under `training_211213/`. Its geographic exclusion and validation/test files refer to the original fixed partition. Both models' results are local course-evaluator scores.
