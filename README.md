# Digit Recognition: Classical ML Handwritten Digit Classification

A lightweight machine learning repository for classifying handwritten digits (`0–9`) from 8×8 grayscale images using three classical classifiers: a Decision Tree, a Linear Support Vector Machine (SVM), and a Radial Basis Function (RBF) SVM. Each model is trained in its own Jupyter notebook on identical stratified data splits and exported as a pre-trained `.joblib` artifact ready for immediate CPU inference.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Architecture & Workflow](#architecture--workflow)
- [Models & Algorithms](#models--algorithms)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Training & Evaluation](#training--evaluation)
- [Repository Files & Saved Artifacts](#repository-files--saved-artifacts)
- [Installation & Usage](#installation--usage)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [License & Attribution](#license--attribution)

---

## Project Overview

Deep neural networks are often overkill for low-resolution, structured image classification tasks. When working with 8×8 grayscale digit images (64 numerical features per sample), classical machine learning algorithms such as Decision Trees and Support Vector Machines provide an ideal balance of simplicity, speed, and efficiency.

This project demonstrates an end-to-end classical ML workflow—from loading and reshaping 8×8 digit matrices to training, evaluating, and serializing three distinct classifiers—delivering fast training, a minimal memory footprint, and near-instantaneous CPU inference without requiring GPUs or heavy deep learning frameworks.

---

## Key Features

- **8×8 Grayscale Pixel Representation:** Flattens 8×8 digit image matrices into 64-dimensional numerical feature vectors on a `0–16` pixel intensity scale.
- **Multi-Model Comparison:** Implements three distinct classifiers (`DecisionTreeClassifier`, Linear `SVC`, and RBF `SVC`) trained and tested on identical stratified data splits.
- **Pre-Trained `.joblib` Artifacts:** Exports all three fitted models (`decision_tree_model.joblib`, `linear_svm_model.joblib`, and `rbf_svm_model.joblib`) for zero-retraining inference.
- **Standalone Python Inference:** Simple `joblib.load()` workflow to test predictions on sample digits from `scikit-learn` or external digit image files (`.png`, `.jpg`).

---

## Architecture & Workflow

```
+-------------------------------------------------------------------+
|                      8x8 Digit Image Input                        |
|          (8x8 grayscale matrix, pixel values 0 to 16)             |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|               Input Validation & Reshaping (1, 64)                |
|      Flatten 8x8 matrix into a 64-feature row vector (1, 64)      |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Load Saved .joblib Classifier                     |
|  (decision_tree_model / linear_svm_model / rbf_svm_model.joblib)  |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                   Model Prediction (.predict())                   |
|        Evaluate decision rules or SVM margin in 64D space         |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                   Predicted Digit Class (0-9)                     |
|               Integer class label returned to caller              |
+-------------------------------------------------------------------+
```

---

## Models & Algorithms

Three classical supervised learning classifiers are implemented across separate notebooks:

- **Decision Tree (`DecisionTreeClassifier`):** Learns a hierarchy of axis-aligned threshold splits over individual pixel intensities (`0–63`). Fast and interpretable, though prone to overfitting on subtle stroke variations.
- **Linear SVM (`SVC` with `kernel="linear"`):** Finds maximum-margin linear hyperplanes separating the ten digit classes in 64-dimensional pixel space.
- **RBF SVM (`SVC` with `kernel="rbf"`):** Uses a non-linear Radial Basis Function kernel to project pixel vectors into a higher-dimensional space, capturing curved decision boundaries between visually similar digits.

| Model | Algorithm / Class | Verified Key Parameters | Saved Artifact |
| :--- | :--- | :--- | :--- |
| **Decision Tree** | `sklearn.tree.DecisionTreeClassifier` | `random_state=0` | `decision_tree_model.joblib` |
| **Linear SVM** | `sklearn.svm.SVC` | `kernel="linear"`, `gamma=0.001` | `linear_svm_model.joblib` |
| **RBF SVM** | `sklearn.svm.SVC` | `kernel="rbf"`, `gamma=0.001` | `rbf_svm_model.joblib` |

---

## Dataset & Preprocessing

All three notebooks use the built-in Optical Recognition of Handwritten Digits dataset via `sklearn.datasets.load_digits()`:

- **Total Samples:** 1,797 grayscale images of handwritten digits (`0` through `9`).
- **Image Dimensions:** 8×8 pixels per image, reshaped via `digits.images.reshape((n_samples, -1))` into 64-feature vectors.
- **Pixel Intensity Scale:** Floating-point / integer values ranging from `0` (white/background) to `16` (black/foreground).
- **Train / Test Split:** Every notebook applies the exact same split using `train_test_split`:
  - `test_size=0.2` (80% training / 20% testing — 1,437 training samples and 360 test samples)
  - `stratify=digits.target` (preserves balanced class proportions across all 10 digits)
  - `random_state=42` (ensures reproducibility across all three models)

---

## Training & Evaluation

Each notebook trains its respective classifier on `(X_train, y_train)` and evaluates predictions on the held-out `X_test` split using:

1. **Classification Report (`metrics.classification_report`):** Per-class precision, recall, F1-score, and overall test accuracy.
2. **Confusion Matrix (`metrics.ConfusionMatrixDisplay.from_predictions`):** Visualizes true vs. predicted digit labels to highlight common misclassifications.
3. **Error Inspection:** Plots sample misclassified test images alongside their true and predicted labels (`np.where(y_test != predicted)[0]`).

> **Detailed Metrics & Model Comparison:** To avoid duplicating evaluation results, all test accuracy scores, macro precision/recall/F1 metrics, per-class findings, and the final model recommendation are documented in **[conclusion.md](./conclusion.md)**.

---

## Repository Files & Saved Artifacts

```
digits/
├── README.md                    # Project documentation and inference guide
├── requirements.txt             # Python dependencies
├── conclusion.md                # Evaluation metrics, error analysis, and final verdict
├── model.ipynb                  # Decision Tree training, evaluation, and export notebook
├── model_linear_svm.ipynb       # Linear SVM training, evaluation, and export notebook
├── model_rbf_svm.ipynb          # RBF SVM training, evaluation, and export notebook
├── decision_tree_model.joblib   # Serialized DecisionTreeClassifier artifact
├── linear_svm_model.joblib      # Serialized Linear SVC artifact
└── rbf_svm_model.joblib         # Serialized RBF SVC artifact
```

### Purpose of Model Artifacts

1. **`decision_tree_model.joblib` (~51 KB):** Serialized `DecisionTreeClassifier(random_state=0)` model. Compact and fast to load for rule-based baseline predictions.
2. **`linear_svm_model.joblib` (~261 KB):** Serialized `SVC(gamma=0.001, kernel="linear")` model containing learned linear decision boundaries across the 10 digit classes.
3. **`rbf_svm_model.joblib` (~457 KB):** Serialized `SVC(gamma=0.001, kernel="rbf")` model storing support vectors for non-linear kernel classification.

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/garvmahajan20/digits.git
cd digits
```

### 2. Set Up a Virtual Environment & Install Dependencies

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Open the Notebooks

Launch Jupyter to inspect or re-run any of the training and evaluation notebooks:

```bash
jupyter notebook
```

Open `model.ipynb`, `model_linear_svm.ipynb`, or `model_rbf_svm.ipynb` in the browser interface. Each notebook also includes an interactive file-picker cell (using `tkinter` and `Pillow`) to test predictions on external image files.

### 4. Running Standalone Inference (Python Example)

Save and run the following script from the repository root to load a pre-trained `.joblib` model and run predictions on both a `load_digits()` sample and a custom digit image file (`.png` / `.jpg`):

```python
import joblib
import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

# Load the saved RBF SVM model
# Swap to "linear_svm_model.joblib" or "decision_tree_model.joblib" to compare models
model = joblib.load("rbf_svm_model.joblib")

# 1. Quick sanity check on a sample digit from scikit-learn's digits dataset
digits = load_digits()
sample_image = digits.images[0]        # Shape: (8, 8), pixel values in 0..16
true_label = digits.target[0]

sample_features = sample_image.reshape(1, 64)
predicted_digit = model.predict(sample_features)[0]
print(f"Dataset Sample -> True Label: {true_label} | Predicted Digit: {predicted_digit}")


# 2. Predict from an external handwritten digit image (.png / .jpg)
def predict_digit_from_image(image_path: str, model) -> int:
    # Convert to grayscale and resize to 8x8 to match training dimensions
    img = np.array(
        Image.open(image_path).convert("L").resize((8, 8), Image.Resampling.LANCZOS),
        dtype=float,
    )

    # Auto-invert if background is bright (e.g., black ink on white paper)
    if img.mean() > 127:
        img = 255.0 - img

    # Scale pixel intensities to the 0-16 range expected by the model
    if img.max() > 0:
        img = (img / img.max()) * 16.0

    # Flatten to (1, 64) and predict
    return int(model.predict(img.reshape(1, 64))[0])


# Example usage with a local image file
image_path = "sample_digit.png"
custom_prediction = predict_digit_from_image(image_path, model)
print(f"Image File ({image_path}) -> Predicted Digit: {custom_prediction}")
```

---

## Limitations & Future Improvements

- **Low Spatial Resolution:** The 8×8 (64-pixel) representation loses fine stroke detail compared to higher-resolution benchmarks such as 28×28 MNIST.
- **Preprocessing Sensitivity for Custom Inputs:** While the inference helper handles resizing, auto-inversion, and `0–16` scaling automatically, best accuracy still requires the digit to be roughly centered with high contrast (e.g., dark ink on a plain white background).
- **Potential Extensions:**
  - Add a lightweight web or desktop drawing canvas (e.g., Gradio, Streamlit, or Tkinter) with automatic centering and bounding-box normalization.
  - Experiment with feature engineering such as Histogram of Oriented Gradients (HOG) or hyperparameter tuning via `GridSearchCV`.

---

## License & Attribution

- **Dataset Attribution:** Uses the Optical Recognition of Handwritten Digits dataset bundled with `scikit-learn` (`sklearn.datasets.load_digits()`), originally sourced from the UCI Machine Learning Repository (E. Alpaydin and C. Kaynak, 1998).
- **Repository Code & Artifacts:** Provided for educational and demonstration purposes. Feel free to fork, adapt, and extend the notebooks and saved model artifacts with attribution.
