# REMBRANE
### Intelligence Beyond Imaging

An AI-powered Brain MRI Classification System using Deep Learning and Transfer Learning.

## Overview

REMBRANE is a web-based AI project designed to classify brain MRI images into four categories using a deep learning model.

The system combines a web interface with a TensorFlow-based image classification model to provide automated predictions from uploaded MRI scans.

## Key Features

- MRI image upload with drag-and-drop support.
- Automatic image classification.
- Four classification categories:
  - Glioma
  - Meningioma
  - Pituitary
  - No Tumor
- Model confidence display.
- Classification results through a web interface.
- Responsive frontend design.

## Technology Stack

**Frontend**
- HTML5
- CSS3
- JavaScript

**Backend**
- Python
- Flask
- Flask-CORS

**Artificial Intelligence**
- TensorFlow
- Keras
- MobileNetV2
- Transfer Learning
- NumPy
- Pillow

## Model Information

REMBRANE uses MobileNetV2 with transfer learning for brain MRI image classification.

| Parameter | Details |
|---|---|
| Model Architecture | MobileNetV2 |
| Input Image Size | 224 × 224 |
| Number of Classes | 4 |
| Training Dataset | BDNeuro-MRI |
| Training Epochs | Up to 12 |
| Optimizer | Adam |
| Evaluation Metric | Classification Accuracy |

### Model Evaluation

The model achieved an overall test accuracy of **82.56%** on the held-out test dataset.

This is an experimental result and does not represent clinical diagnostic performance.

## Project Structure

```text
REMBRANE/
│
├── assets/
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── class_names.json
│   ├── requirements.txt
│   └── brain_tumor_model.keras
│
├── screenshots/
│
├── index.html
├── style.css
├── script.js
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/REMBRANE.git
cd REMBRANE
```

### 2. Create a virtual environment

```bash
cd backend
python -m venv .venv
```

### 3. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the Flask backend

```bash
python app.py
```

The backend runs at:

```text
http://127.0.0.1:5000
```

### 6. Launch the frontend

Open the main `index.html` file using VS Code Live Server.

## Dataset

The project uses the BDNeuro-MRI dataset.

The dataset contains brain MRI images organized into four classification categories.

Dataset source: Mendeley Data.

The dataset is not included in this repository.

## Future Improvements

- Grad-CAM-based visual explainability.
- Improved model performance and generalization.
- Enhanced MRI visualization.
- PDF report generation.
- Cloud deployment.
- Improved mobile accessibility.

## Medical Disclaimer

REMBRANE is an academic and educational research project.

It is not a clinically validated medical diagnostic system. Its predictions must not be used for medical decisions or as a substitute for professional medical evaluation.

## Author

Developed as an academic AI/ML project.

**REMBRANE — Intelligence Beyond Imaging.**

## 📸 Project Screenshots

### 1. Homepage
![REMBRANE Homepage](screenshots/s1.jpeg)

### 2. MRI Upload Interface
![MRI Upload](screenshots/s2.jpeg)

### 3. AI Prediction Results
![AI Prediction Results](screenshots/s3.jpeg)

### Grad-CAM Heatmap Visualization

Visual explanation of the image regions that influenced the model's prediction.

![REMBRANE Grad-CAM Heatmap](screenshots/s4.jpeg)
