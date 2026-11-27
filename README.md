# Parking Space Detection using YOLOv8

A Computer Vision project for detecting parking spaces using YOLOv8. The project covers dataset exploration, annotation visualization, model training, evaluation, and inference through a Python application.

## Project Overview

This project uses object detection to identify parking spaces in images and videos. It uses a YOLOv8 model fine-tuned on a custom parking space dataset.

The goal is to explore the complete object detection workflow, from preparing and understanding the dataset to training the model and evaluating its predictions.

## Live Demo

The application is deployed on Streamlit and is available here:

**[Parking Spot Finder – Live Application](https://mariamhany4-parking-space-detection-yolov8-app-erd4tp.streamlit.app/)**

## Application Screenshots

### Home
![Home](assets/screenshots/home.png)

### Image Detection
![Image Detection](assets/screenshots/image_detection.png)

![Image Detection Results](assets/screenshots/image_detection2.png)

### Video Detection
![Video Detection](assets/screenshots/video_detection.png)

![Video Detection Results](assets/screenshots/video_detection2.png)

## Dataset

The project uses a custom parking space detection dataset from Roboflow.

- **Workspace:** `muhammad-syihab-bdynf`
- **Project:** `parking-space-ipm1b`
- **Version:** 4
- **Format:** YOLOv8
- **Splits:** Training, Validation, and Testing

The dataset is downloaded and prepared in YOLOv8 format, with images and corresponding annotation files.

The dataset is not included in this repository. Refer to the original Roboflow project to access it.

## Model Training

The project uses the pretrained `yolov8n.pt` model as the starting point and fine-tunes it on the parking space dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 100 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Patience | 20 |
| Random Seed | 42 |

Training includes validation and automatic generation of performance plots.

## Evaluation

The model is evaluated on the test set using standard object detection metrics:

- Precision
- Recall
- mAP@50
- mAP@50-95

Training and evaluation visualizations are available in the `runs/` directory.

## Project Structure

```text
parking-space-detection-yolov8/
│
├── app.py
├── utils.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── parking_space_detection.ipynb
│
├── configs/
│   └── data.yaml
│
├── models/
│   └── best.pt
│
├── runs/
│   └── detect/
│       └── yolov8n_custom/
│           ├── results.png
│           ├── confusion_matrix.png
│           ├── confusion_matrix_normalized.png
│           ├── BoxPR_curve.png
│           ├── BoxF1_curve.png
│           ├── BoxP_curve.png
│           ├── BoxR_curve.png
│           └── results.csv
│
├── predictions/
│   ├── images/
│   └── videos/
│
└── assets/
    ├── screenshots/
    │   ├── home.png
    │   ├── image_detection.png
    │   ├── image_detection2.png
    │   ├── video_detection.png
    │   └── video_detection2.png
    │
    └── sample_predictions/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/MariamHany4/parking-space-detection-yolov8.git

cd parking-space-detection-yolov8
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the application using:

```bash
python app.py
```

## Training

The training and experimentation workflow is documented in the Jupyter notebook under `notebooks/`.

The notebook covers dataset inspection, annotation visualization, model training, validation, testing, and prediction.

## Future Improvements

- Improve detection performance under different lighting and parking conditions.
- Test the model on additional parking environments.
- Extend the system toward real-time parking occupancy monitoring.
- Integrate parking space tracking and availability information.