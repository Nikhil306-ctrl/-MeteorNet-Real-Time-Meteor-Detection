# ☄️ MeteorNet — Real-Time Meteor Detection

<div align="center">

<img src="assets/banner.png" width="100%" alt="MeteorNet Banner">

### Binary sky-image classification · Comparative deep-learning research

**20,000 images · 10 architectures · 3,000 held-out test images**

</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Models-10%20architectures-purple" alt="Models">
  <img src="https://img.shields.io/badge/Evaluation-Held--out%20Test%20Set-green" alt="Evaluation">
</p>

---

## At a glance

| Recorded result | What it means |
|---|---|
| **99.30% accuracy (ResNet34)** | 2,979 of 3,000 test images classified correctly |
| **0.999640 ROC-AUC (DenseNet121)** | Highest discrimination score among the ten experiments |
| **8 false positives (ResNet18)** | Fewest mistaken meteor detections among the models |

**My contribution — Nikhil Vijapur:** As part of an academic team at KLE Technological University, I worked across dataset preparation and audit, model training, comparative evaluation, and project documentation. The results below are team research outcomes, not a claim of sole authorship.

[Results](#final-ten-model-evaluation) · [Methodology](#methodology) · [Dataset audit](DATASET_AUDIT.md) · [Run the code](#getting-started) · [Limitations](#dataset-limitations-and-evaluation-considerations)

## Project overview

MeteorNet is an academic deep-learning project that classifies sky images into two categories:

- **Meteor (0):** an image labelled as containing a meteor.
- **Non-Meteor (1):** an image labelled as not containing a meteor.

This implementation performs **image-level binary classification**. It does not produce bounding boxes, locate meteor coordinates, or claim continuous live-video detection.

The dataset used for the experiments contains **20,000 JPG images**: 10,000 meteor and 10,000 non-meteor images.

## Final ten-model evaluation

| Model | Accuracy | ROC-AUC | Correct | TP | FN | FP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet34 | 99.3000% | 0.999384 | 2979/3000 | 1495 | 5 | 16 | 1484 |
| DenseNet121 | 99.1333% | 0.999640 | 2974/3000 | 1491 | 9 | 17 | 1483 |
| VGG16 | 99.0333% | 0.999323 | 2971/3000 | 1485 | 15 | 14 | 1486 |
| ResNet18 | 99.0000% | 0.999261 | 2970/3000 | 1478 | 22 | 8 | 1492 |
| InceptionV3 | 98.7000% | 0.999426 | 2961/3000 | 1479 | 21 | 18 | 1482 |
| AlexNet | 98.6333% | 0.998572 | 2959/3000 | 1473 | 27 | 14 | 1486 |
| EfficientNet-B0 | 98.6000% | 0.998811 | 2958/3000 | 1483 | 17 | 25 | 1475 |
| MobileNetV2 | 98.5667% | 0.998946 | 2957/3000 | 1480 | 20 | 23 | 1477 |
| ShuffleNetV2 x1.0 | 98.5667% | 0.999351 | 2957/3000 | 1488 | 12 | 31 | 1469 |
| Custom CNN (GroupNorm) | 97.8000% | 0.997540 | 2934/3000 | 1471 | 29 | 37 | 1463 |

Meteor is the positive class. All results are from the project's recorded experiments on the balanced 3,000-image test split. ResNet34 has the highest accuracy (99.30%); DenseNet121 has the highest ROC-AUC (0.999640); ResNet18 has the fewest false positives (8). Real-time latency and independent-source generalization are not established.

**Artifact status:** These are results recorded during the academic project. The original poster, report and graph assets describe earlier experiments. The repository contains legacy root scripts and a more extensive [configurable implementation](-MeteorNet-Real-Time-Meteor-Detection-main/) with the ten listed model architectures. The latter is not established as the exact historical training snapshot. Original additional experiment artifacts are retained in the [experiment Drive backup](https://drive.google.com/drive/folders/1rWP1N80QkSxXAnLvTKqBgLkWr_aENLkW); access permissions may be required. Model checkpoints and the dataset are not published, and the historical results have not been independently reproduced.

## System architecture

Dataset → group-aware split → preprocessing and training-only augmentation → ten separate model experiments → validation-based checkpoint selection → held-out test evaluation → comparison of metrics.

Inference uses the configured model and checkpoint for single-image classification. Continuous live-video detection is not verified.

## Methodology

1. Inspect and audit the supplied image dataset.
2. Resize images to **224 × 224**.
3. Normalize using ImageNet mean and standard deviation.
4. Apply training augmentation, including rotation (up to 15°) and horizontal flipping.
5. Create a group-based split using filename prefixes, with a **70:15:15** train/validation/test ratio and random seed **42**.
6. Train the ten architectures listed in the final evaluation.
7. Evaluate each model on the same held-out test set using accuracy, precision, recall, F1-score and ROC-AUC.
8. Compare model performance and inspect the confusion matrices and ROC curves.

### Dataset split

| Split | Images |
|---|---:|
| Training | 14,000 |
| Validation | 3,000 |
| Test | 3,000 |
| **Total** | **20,000** |

The split groups images by filename prefix rather than assigning every image independently. This is intended to reduce the chance of related filename groups crossing dataset splits.

## Dataset source and attribution

The original archive, **`D_2 DATASET (METEORS).zip`**, was provided for the project by the faculty guide through senior students for academic project use. The original upstream/public source and redistribution licence have not been independently verified.

The dataset archive is therefore **not included in this repository**. Obtain it through the authorized academic source and place the extracted images in the expected directory structure:

```text
D_2 DATASET (METEORS)/
└── sum_images/
    ├── meteor/
    └── non_meteor/
```

Please do not redistribute the archive without permission from its owner/provider.

## Dataset limitations and evaluation considerations

- The meteor and non-meteor classes have different filename-year distributions in the supplied dataset.
- Filename-prefix grouping helps avoid some related-image split overlap, but does not prove that all near-duplicate or source-related leakage has been eliminated.
- Exact duplicate scanning found no byte-identical images; near-duplicates have not been ruled out.
- Independent evaluation on a separately collected and labelled dataset is still needed to assess generalization.
- The reported test metrics apply to this dataset and split only.

## Technology stack

- Python
- PyTorch and Torchvision
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- CUDA-enabled GPU for model training

## Repository structure

Two generations of the code are retained:

| Location | Purpose |
|---|---|
| [Configurable pipeline](-MeteorNet-Real-Time-Meteor-Detection-main/) | Model factory, dataset transforms, group-aware splitting, training, held-out evaluation and single-image prediction |
| [Legacy root scripts](train.py) | Earlier custom CNN / ResNet18 experiments using 128×128 inputs and an image-level 80/20 split |
| [Dataset audit](DATASET_AUDIT.md) | Dataset provenance, grouping and leakage considerations |
| [Assets](assets/) | Existing project visuals |

```text
MeteorNet/
├── assets/
├── train.py                  # legacy root experiment
├── evaluate.py
├── predict.py
├── inspect_dataset.py
├── inspect_sources.py
├── src/
├── DATASET_AUDIT.md
├── requirements.txt
└── -MeteorNet-Real-Time-Meteor-Detection-main/
    ├── configs/
    ├── src/
    ├── train.py
    ├── evaluate.py
    ├── predict.py
    ├── requirements.txt
    └── README.md             # detailed historical pipeline guide
```

## Getting started

Use the configurable implementation for new group-aware experiments; the legacy root scripts do not use the final experiment protocol.

### 1. Clone the repository and enter the configurable implementation

```bash
git clone https://github.com/Nikhil306-ctrl/-MeteorNet-Real-Time-Meteor-Detection.git
cd ./-MeteorNet-Real-Time-Meteor-Detection/-MeteorNet-Real-Time-Meteor-Detection-main
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Use Python 3.11. Install a compatible PyTorch/Torchvision build for your system using the [official selector](https://pytorch.org/get-started/locally/), then install remaining dependencies.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Check that the tools load (no dataset needed)

```bash
python train.py --help
python evaluate.py --help
python predict.py --help
```

A CPU-only model-shape check with synthetic input, no pretrained weights and no dataset download:

```bash
python -c "import torch; from src.models import build_model; m=build_model('resnet34', pretrained=False).eval(); y=m(torch.zeros(1,3,224,224)); assert tuple(y.shape)==(1,2); print('OK:', tuple(y.shape))"
```

These commands check the installation and model interface; they do not reproduce the experiment accuracy.

**Verification for this documentation update:** Nine configurable Python source files parsed successfully; the default configuration passed validation. A synthetic 120-sample prefix-group split was deterministic, assigned every sample exactly once, had no groups crossing partitions, and retained both classes in each split (80/20/20 samples). All ten reported accuracy values agree with their listed confusion-matrix counts. The model-shape command, CLI execution and historical GPU runs were not executed in this check because PyTorch and the original experiment assets were unavailable.

### 5. Run a new training experiment (authorized dataset required)

After obtaining the dataset through its authorized source, extract it into the repository root (beside the configurable code directory), or adjust the path below. The default configuration uses 224×224 input, ImageNet normalization, a 70/15/15 prefix-group split and seed 42.

```bash
python train.py --config configs/default.json --data "../D_2 DATASET (METEORS)/sum_images" --model resnet34 --experiment-name resnet34_run
```

This is an example of a **new** experiment, not a guarantee of reproducing historical metrics. Saved files include a best and last checkpoint, configuration, split manifest, training history and graphs.

### 6. Evaluate and predict

Use the checkpoint and its original split manifest to evaluate:

```bash
python evaluate.py --checkpoint models/resnet34_run_best.pth --data "../D_2 DATASET (METEORS)/sum_images" --split test
python predict.py --checkpoint models/resnet34_run_best.pth --image "path/to/image.jpg"
```

Only load checkpoints you trust. Prediction is for a **single image**, not a live camera or streaming-video demo. Keep the saved split manifest and configuration with the results for reproducibility.

For historical report/poster profiles and detailed options, see the [pipeline guide](-MeteorNet-Real-Time-Meteor-Detection-main/README.md).

## Repository

[GitHub — MeteorNet: Real-Time Meteor Detection](https://github.com/Nikhil306-ctrl/-MeteorNet-Real-Time-Meteor-Detection)

---

<div align="center">

### ☄️ MeteorNet

**Detect. Predict. Stay Ahead.**

*An academic project exploring deep-learning-based classification of meteor and non-meteor sky images.*

</div>
