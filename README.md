# Breast Cancer Classification Using Neural Networks

## 📌 Project Overview

This project aims to classify breast cancer tumors as **Malignant (M)** or **Benign (B)** using Artificial Neural Networks (ANN).

The project uses the Breast Cancer Wisconsin Diagnostic Dataset and explores the effect of applying Principal Component Analysis (PCA) on neural network performance.

It also includes an interactive web application built with Streamlit to make predictions using the trained models.

## 🎯 Project Objectives

- Analyze and understand the Breast Cancer Wisconsin Diagnostic Dataset.
- Build and train Single-Layer Perceptron (SLP) and Multi-Layer Perceptron (MLP) models.
- Apply PCA for dimensionality reduction.
- Compare model performance with and without PCA.
- Evaluate the trained models using classification metrics.
- Develop an interactive prediction application using Streamlit.

## 📊 Dataset

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

The dataset contains 30 numerical features extracted from digitized images of fine needle aspirates (FNA) of breast masses.

**Target Classes:**
- `0` – Malignant (M)
- `1` – Benign (B)

## 🧠 Models Implemented

Four neural network models were developed:

1. **ANN-SLP:** Single-Layer Perceptron.
2. **ANN-MLP:** Multi-Layer Perceptron.
3. **ANN-SLP + PCA:** SLP trained using PCA-transformed features.
4. **ANN-MLP + PCA:** MLP trained using PCA-transformed features.

## ⚙️ Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 📁 Project Structure

```text
Breast-Cancer-Classification/
│
├── app.py
├── Main.ipynb
├── breast_cancer.csv
├── preprocessing.joblib
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    ├── ann_slp.keras
    ├── ann_mlp.keras
    ├── ann_slp_pca.keras
    └── ann_mlp_pca.keras
```

## 🚀 Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Breast-Cancer-Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

## 📈 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The project compares the four models to investigate the effect of PCA on classification performance.

## 🌐 Web Application

The Streamlit application allows users to:

- Select one of the four trained models.
- Enter the 30 required input features.
- Get a breast cancer classification prediction.
- View the predicted class probabilities.

## ⚠️ Disclaimer

This project is developed for educational purposes only. It is not intended to replace professional medical diagnosis or clinical decision-making.
