# 🏃 Walk vs Run Activity Classification using Wearable Sensor Data

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-yellow)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

This project builds machine learning and deep learning models to classify whether a person is walking or running using wearable motion sensor data. 

The dataset contains accelerometer and gyroscope readings collected during physical activities. Multiple architectures were implemented and compared, ranging from classical machine learning baselines to sequence-based LSTM networks.

---

## 📊 Dataset Information

- ~88,000 wearable sensor observations
- Binary classification problem:
  - Walking
  - Running
- Sensor readings collected from:
  - Accelerometer
  - Gyroscope

### Original Features
- `acceleration_x`
- `acceleration_y`
- `acceleration_z`
- `gyro_x`
- `gyro_y`
- `gyro_z`
- `wrist`

### Engineered Features
Additional motion-intensity features:
- `accel_magnitude`
- `gyro_magnitude`

Magnitude features were computed using the L2 norm to capture total movement intensity independent of sensor direction:

$$\sqrt{x^2 + y^2 + z^2}$$

---

## ⚙️ Technical Approach

### 1. Exploratory Data Analysis (EDA)
- Class distribution analysis
- Sensor signal histograms
- Box plots by activity
- Correlation heatmaps
- Time-series visualization of motion signals

### 2. Data Preprocessing
- Removed metadata columns (`date`, `time`, `username`)
- Applied `StandardScaler` (fit strictly on training data to prevent leakage)
- Stratified Train / Validation / Test split
- Sliding-window sequence generation for LSTM

### 3. Feature Engineering
Engineered magnitude-based features to improve representation of overall motion dynamics and resolve scale differences between sensors.

### 4. Models Implemented
- Logistic Regression (Baseline)
- Shallow Neural Network
- Deep Neural Network
- Deep Neural Network + Batch Normalization
- LSTM using sliding-window sequences

---

## 📈 Model Performance

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | ~95.4% | 0.9908 |
| Shallow Neural Network | ~99.2% | 0.9996 |
| Deep Neural Network | ~99.36% | 0.9998 |
| Deep NN + BatchNorm | ~99.3% | 0.9998 |
| LSTM | ~99.3% | 0.9998 |

---

## 🔍 Key Findings

- **Sensor Importance:** Accelerometer signals were significantly more discriminative than gyroscope signals.
- **Model Dominance:** Deep learning models substantially outperformed linear baselines.
- **Feature Engineering:** Magnitude-based features captured total sensor intensity independent of axis direction, improving separation between walking and running activities.
- **Sequential Context:** Sequence-based LSTM provided only marginal gains over feedforward neural networks for this specific classification task.
- **Generalization:** Temporal leakage risks and single-user generalization limitations were identified, noting that expanding the dataset with additional participants would be necessary for evaluating real-world robustness.

---

## 🚀 How to Run

1. Clone this repository to your local machine.
2. Ensure you have the necessary libraries installed (e.g., TensorFlow, Scikit-Learn, Pandas, NumPy).
3. Download the dataset and place the `walkrun.csv` file inside the `data/` directory.
4. Open and run the main Jupyter Notebook: `walk_run_classification.ipynb`.