# Explainable Medical Image Classification Using Transfer Learning and Grad-CAM

> **Disclaimer:** This project is for educational and academic purposes only. It is not a medical device and does not provide medical diagnosis, advice, or treatment. Predictions and heatmaps may be inaccurate and must not be relied upon for health decisions. Always consult a qualified healthcare professional.

A BCA final-year project (AI & Data Science) that classifies public chest X-ray and dermatology images using transfer learning with pre-trained CNNs, and uses Grad-CAM heatmaps to show which image regions influenced each prediction.

## Features
- Two datasets: Chest X-ray (Pneumonia vs Normal) and HAM10000 (7 skin lesion classes)
- Four backbones: MobileNetV3Small, EfficientNetB0, ResNet50, DenseNet121
- Two-stage training (frozen base, then fine-tuning) with class weighting
- Evaluation: per-class precision, recall, F1, confusion matrix, ROC-AUC
- Grad-CAM overlays for correct and incorrect predictions
- Streamlit demo app with a visible disclaimer

## Project structure
| File | Purpose |
|---|---|
| `config.py` | Paths, class names, hyperparameters |
| `download_dataset.py` | Downloads datasets from Kaggle and builds train/val/test splits |
| `preprocessing.py` | Backbone-specific input preprocessing (shared everywhere) |
| `train_model.py` | Two-stage transfer learning |
| `evaluate.py` | Metrics, confusion matrix, Grad-CAM images |
| `gradcam.py` | Grad-CAM implementation |
| `app.py` | Streamlit demo |

## Setup
Requires Python 3.12 (tested on Windows; CPU is sufficient, a GPU speeds up training).

```powershell
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Get the data
Datasets are not included in this repository. You need a free Kaggle account:

1. Create an API token (Kaggle → Settings → API) and set it:
   ```powershell
   $env:KAGGLE_API_TOKEN = "your-token-here"
   ```
2. Open both dataset pages once while logged in and accept the terms:
   - https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
   - https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
3. Download and organise the data:
   ```powershell
   python download_dataset.py --dataset xray
   python download_dataset.py --dataset derma --max-per-class 1000
   ```
Images are split (70/15/15) into `data/<dataset>/{train,val,test}/<class>/`. For HAM10000 the split is by lesion ID to avoid leakage between sets.

## Train
```powershell
python train_model.py --dataset xray --backbone MobileNetV3Small
python train_model.py --dataset derma --backbone EfficientNetB0
```
Backbones: `MobileNetV3Small`, `EfficientNetB0`, `ResNet50`, `DenseNet121`. Models are saved to `models/<dataset>_<backbone>.keras`.

## Evaluate
```powershell
python evaluate.py --dataset xray --backbone MobileNetV3Small
```
Outputs go to `logs/`: `results.csv` (comparison table), per-class CSVs, confusion matrices, and Grad-CAM images in `logs/gradcam/correct` and `logs/gradcam/incorrect`.

## Run the demo
```powershell
streamlit run app.py
```

## Pre-trained models
Download the trained `.keras` files from the [Releases page](https://github.com/<your-username>/<repo-name>/releases) and place them in `models/`.

## Results
| Dataset | Backbone | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---|---|---|---|
| xray | MobileNetV3Small | [..] | [..] | [..] |
| derma | MobileNetV3Small | [..] | [..] | [..] |

Example Grad-CAM outputs: see `docs/images/`.

## Limitations
- Public datasets contain label noise and demographic bias (for example, darker skin tones are underrepresented in HAM10000).
- No external validation: results may not generalise to other hospitals, devices or populations.
- Class imbalance affects per-class performance; look at per-class recall, not just accuracy.
- Heatmaps can highlight dataset artefacts (borders, markers) rather than meaningful features.
- Not clinically validated and not suitable for any real diagnostic use.

## Datasets and acknowledgements
- Kermany et al., Chest X-ray Pneumonia dataset (Mendeley Data): https://doi.org/10.17632/rscbjbr9sj.3
- Tschandl et al., HAM10000 (2018): https://doi.org/10.7910/DVN/DBW86T
- Selvaraju et al., Grad-CAM (ICCV 2017)

Please check each dataset's licence before reuse.

## Licence
Code released under the MIT Licence (see `LICENSE`). Datasets remain under their original licences.