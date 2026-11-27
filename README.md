# Parking Space Detection Using YOLOv8

A computer vision project for detecting parking spaces using YOLOv8. The project covers dataset exploration, annotation visualization, model training, evaluation, and inference on images and videos.

## Overview

This project uses the YOLOv8 Nano model (`yolov8n.pt`) as a starting point and fine-tunes it on a parking space detection dataset.

The workflow includes inspecting the dataset, visualizing bounding box annotations, training the model, evaluating its performance on a separate test split, and running predictions on new images and videos.

## Dataset

The dataset was obtained from [Roboflow](https://roboflow.com/) and downloaded in YOLOv8 format.

It contains three splits:
- Training
- Validation
- Testing

The notebook includes code to inspect the dataset structure, examine annotation files, check class information, and visualize bounding boxes on sample images.

## Model Training

The project uses YOLOv8 Nano with the following configuration:

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 100 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Patience | 20 |
| Random Seed | 42 |

The best-performing checkpoint is saved as `best.pt`.

## Evaluation

The trained model is evaluated using the test split.

The evaluation includes:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Confusion Matrix
- Precision-Recall Curve
- F1 Curve

## Inference

The trained model can be used to detect parking spaces in:

- Individual images
- Video files

Predictions are saved using the Ultralytics prediction pipeline.

## Project Structure

```text
parking-space-detection-yolov8/
│
├── parking_space_detection.ipynb
├── README.md
└── runs/
    └── detect/
        └── yolov8n_custom/
            ├── weights/
            │   ├── best.pt
            │   └── last.pt
            └── results.png
```
