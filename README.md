# Brain Tumor Detection using YOLO11n

Brain tumor detection on brain MRI images using **YOLO11n** and **Transfer Learning**. The project explores three MRI views: **Sagittal, Axial, and Coronal**, with a two-class detection task.

## Project Overview

The goal is to train and evaluate object-detection models that identify annotated regions in MRI images and classify them as:

- `negative`
- `positive`

Four YOLO11n models were trained and evaluated:
- Sagittal
- Axial (Original)
- Coronal
- Axial (Balanced)

## Dataset

Dataset: [Brain Tumor Object Detection Datasets – Kaggle](https://www.kaggle.com/datasets/davidbroberts/brain-tumor-object-detection-datasets)

The project uses three MRI views:
- **Sagittal**
- **Axial**
- **Coronal**

The balanced Axial dataset is evaluated separately from the original Axial dataset.

## Model and Training

- **Architecture:** YOLO11n
- **Approach:** Transfer Learning
- **Framework:** Ultralytics
- **Epochs:** 50
- **Image size:** 640 × 640
- **Batch size:** 8
- **Training device:** Apple Silicon MPS
- **Classes:** `negative`, `positive`

## Test Results

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Sagittal | 45.2% | 78.1% | 54.0% | 39.0% |
| Axial (Original) | 84.7% | 75.2% | 86.2%* | 61.0%* |
| Coronal | 54.1% | 72.4% | 63.3% | 46.1% |
| **Axial (Balanced)** | **85.4%** | **92.0%** | **96.7%** | **73.3%** |

**Note:** The Original Axial test set contained no positive-class instances. Its overall metrics therefore do not demonstrate positive-class tumor detection and should not be directly compared with the other models for that purpose. The models were evaluated on different test splits, so this is an experimental comparison rather than a fully controlled benchmark.

## Prediction Examples

The following images show model predictions with bounding boxes on test MRI images.

![Prediction example 1](docs/examples/prediction_1.jpg)
![Prediction example 2](docs/examples/prediction_2.jpg)
![Prediction example 3](docs/examples/prediction_3.jpg)
![Prediction example 4](docs/examples/prediction_4.jpg)

More prediction examples are available in [`docs/examples/`](docs/examples/).

## Installation

```bash
pip install ultralytics opencv-python matplotlib
```

## Run Inference

```python
from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
    source="path/to/mri_image.jpg",
    imgsz=640,
    conf=0.25,
    device="mps"
)

for result in results:
    result.show()
```

Replace `best.pt` with the path to the trained model weights. Use `device="cpu"` if MPS is unavailable.

## Project Structure

```text
Brain-Tumor-Detection-YOLO11/
├── docs/
│   └── examples/
│       ├── prediction_1.jpg
│       ├── prediction_2.jpg
│       └── ...
├── README.md
└── ...
```

## Limitations

This project is an educational machine-learning experiment. Its results are not a substitute for professional medical interpretation, and the models are not approved or validated for clinical diagnosis. Performance may vary across datasets, MRI scanners, and imaging conditions.

## Author

**Davit Poghosyan**

- GitHub: [@DavitPoghosyan2007](https://github.com/DavitPoghosyan2007)# Brain-Tumor-Detection-YOLO11
Brain tumor detection using YOLO11n and transfer learning on MRI images (Sagittal, Axial, Coronal)
