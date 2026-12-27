
# Deep Learning-Based Object Detection for Automated Bottled Water Packaging Inspection

## 1. Project Overview

This project develops a deep learning-based object detection system for identifying bottled water packaging components in manufacturing environments.

The system uses YOLO (You Only Look Once) object detection to identify three packaging components:

- **Bottle**
- **Cap**
- **Label**

The developed application provides image and video inspection through a Streamlit dashboard.

## 2. Project Objectives

- Detect bottled water packaging components using deep learning.
- Apply YOLO-based object detection to image and video inputs.
- Display detected objects with bounding boxes, class labels, and confidence scores.
- Provide an interactive dashboard for visual inspection.
- Explore object tracking for bottle counting in video streams.

## 3. Dataset

The project uses a bottled water packaging dataset obtained from Figshare.

Dataset source: https://doi.org/10.6084/m9.figshare.34056630

The dataset contains three object classes:

| Class ID | Class Name |
|---|---|
| 0 | Cap |
| 1 | Label |
| 2 | Bottle |

## 4. Technologies and Tools

- Python
- Ultralytics YOLO
- PyTorch
- OpenCV
- Streamlit
- Pillow
- Pandas

## 5. Dashboard Features

### Image Inspection
- Upload an image for object detection.
- Display bounding boxes and class labels.
- Show detected object counts and inference time.

### Video Inspection
- Upload a video for frame-by-frame object detection.
- Display annotated video output.
- Apply ByteTrack for object tracking.
- Display tracked bottle IDs and detection statistics.

**Note:** Bottle counting based on tracking IDs may be affected by tracking loss or ID switching.

## 6. Project Structure

```text
bottled-water-packaging-inspection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    └── best.pt
```

## 7. Installation and Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the dashboard

```bash
streamlit run app.py
```

The application will open in the local browser.

## 8. Model Information

The dashboard currently uses the trained YOLO model stored at:

`models/best.pt`

Class names:

- Cap
- Label
- Bottle

## 9. Project Status

The local dashboard supports image inspection, video inspection, and object tracking.

Public deployment and final performance evaluation are still in progress.

## 10. Author

Developed as an individual academic project for the Deep Learning for Real-World Applications assignment.
