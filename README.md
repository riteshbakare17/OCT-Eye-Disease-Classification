# Retinal OCT Eye Disease Classification Using Deep Learning

An end-to-end deep learning project that classifies retinal Optical Coherence Tomography (OCT) images into four categories: **CNV, DME, DRUSEN, and NORMAL**.

Built using TensorFlow, Keras, MobileNetV3Large and Transfer Learning, this project provides an interactive Streamlit application with Grad-CAM visualizations, model evaluation and patient-level dataset validation.

**Repository:** https://github.com/riteshbakare17/OCT-Eye-Disease-Classification

---

## 1. Project Overview

Optical Coherence Tomography (OCT) is a non-invasive imaging technique used to capture cross-sectional images of the retina.

This project uses a convolutional neural network based on MobileNetV3Large to classify retinal OCT images into four categories.

### Supported Classes

| Class | Description |
|---|---|
| CNV | Choroidal Neovascularization |
| DME | Diabetic Macular Edema |
| DRUSEN | Retinal Drusen |
| NORMAL | Normal retinal OCT image |

## 2. Key Features

- Four-class retinal OCT image classification.
- MobileNetV3Large with ImageNet transfer learning.
- Two-stage training and fine-tuning.
- Image preprocessing and data augmentation.
- Class-weighted training to address class imbalance.
- Patient-level data leakage validation.
- Early stopping and model checkpointing.
- Evaluation using accuracy, precision, recall, F1-score and ROC-AUC.
- Confusion matrix and ROC curve visualizations.
- Grad-CAM heatmaps for model explainability.
- Interactive Streamlit web application.
- Automated tests for important project components.

## 3. Model Architecture

The project uses MobileNetV3Large as a pretrained feature extractor.

**Architecture:**

```text
Input Image (224 × 224 × 3)
          |
          v
MobileNetV3Large
(include_top=False)
          |
          v
Global Average Pooling
          |
          v
Dropout (0.3)
          |
          v
Dense Layer (4 neurons)
          |
          v
Softmax Activation
          |
          v
CNV / DME / DRUSEN / NORMAL
```

### Transfer Learning Strategy

**Stage 1 – Feature Extraction**
- Freeze the pretrained MobileNetV3Large backbone.
- Train the newly added classification head.
- Learning rate: 0.001.

**Stage 2 – Fine-tuning**
- Unfreeze the top 30 backbone layers.
- Keep Batch Normalization layers frozen.
- Fine-tune with a smaller learning rate of 0.00001.

## 4. Technologies Used

- Python 3.10–3.12
- TensorFlow and Keras
- MobileNetV3Large
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Pillow
- Streamlit
- Git and GitHub

## 5. Project Structure

```text
OCT-Eye-Disease-Classification/
│
├── app.py
├── train_model.py
├── model.py
├── inference.py
├── gradcam.py
├── evaluate_model.py
├── validate_dataset.py
├── make_patient_split.py
├── config.py
├── utils.py
├── utils_io.py
├── reporting.py
├── recommendation.py
│
├── models/
│   ├── oct_mobilenetv3.keras
│   └── model_metadata.json
│
├── results/
│   ├── classification_report.json
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── roc_curves.png
│   ├── training_curves.png
│   └── test_metrics.json
│
├── dataset/
├── notebooks/
├── tests/
│
├── requirements.txt
├── README.md
└── RUN_GUIDE.md
```

## 6. Dataset Download

The project uses the publicly available **OCT2017 retinal OCT dataset** by Kermany et al.

**Official dataset download:**

https://data.mendeley.com/datasets/rscbjbr9sj/3

- Dataset: Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images.
- Version: 3.
- Original contributors: Daniel Kermany, Kang Zhang and Michael Goldbaum.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- The dataset is approximately 7.86 GB.

Download the dataset from Mendeley Data and extract the OCT images. Follow the dataset's research-use terms and attribution requirements.

### Expected Dataset Structure

The training pipeline expects the following structure:

```text
dataset/
│
├── train/
│   ├── CNV/
│   ├── DME/
│   ├── DRUSEN/
│   └── NORMAL/
│
├── val/
│   ├── CNV/
│   ├── DME/
│   ├── DRUSEN/
│   └── NORMAL/
│
└── test/
    ├── CNV/
    ├── DME/
    ├── DRUSEN/
    └── NORMAL/
```

If your downloaded dataset has a different folder structure, arrange it as shown above or use the provided patient-splitting script.

### Patient-Level Data Splitting

To create a patient-level validation split from an existing OCT dataset:

```bash
python make_patient_split.py --source "C:\path\to\OCT2017" --output dataset --val-fraction 0.1
```

This helps prevent images from the same patient appearing in multiple data splits.

Validate the dataset:

```bash
python validate_dataset.py
```

For additional image and duplicate checks:

```bash
python validate_dataset.py --check-images --check-duplicates
```

## 7. Installation and Setup

### Prerequisites

- Python 3.10, 3.11 or 3.12 (64-bit).
- Git.
- Internet connection for installing dependencies and downloading pretrained ImageNet weights during training.

### Step 1: Clone the Repository

```bash
git clone https://github.com/riteshbakare17/OCT-Eye-Disease-Classification.git

cd OCT-Eye-Disease-Classification
```

### Step 2: Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv

.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

## 8. Run the Application (Without Retraining)

The repository includes a previously trained model and its metadata.

After cloning the repository and installing dependencies, run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

### Application Workflow

1. Open the Streamlit application.
2. Navigate to the disease identification section.
3. Upload a retinal OCT image in JPG or PNG format.
4. View the predicted disease category.
5. Examine the confidence scores for all four classes.
6. View the Grad-CAM heatmap to understand which image regions influenced the prediction.

**Important:** The trained model is used for inference. You do not need to download the training dataset or retrain the model just to run the application.

## 9. Train the Model from Scratch

If you want to reproduce the training process, download and prepare the dataset first.

### Quick Training (CPU-friendly subset)

```bash
python train_model.py --quick
```

### Training on a Larger Subset

```bash
python train_model.py --max-per-class 3000
```

### Full Training

```bash
python train_model.py
```

A GPU environment such as Google Colab is recommended for full training.

The training process generates the trained model, metadata and training reports.

## 10. Model Evaluation

Run the evaluation script after preparing the dataset and training the model:

```bash
python evaluate_model.py
```

The evaluation reports include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

Evaluation files are stored in the `results/` directory.

Refer to `results/test_metrics.json` for the actual test metrics. Results depend on the dataset split and training configuration.

## 11. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) generates a heatmap showing image regions that influenced the model's prediction.

This provides a visual explanation of model behaviour. However, it does not prove that the highlighted region represents the actual disease location.

## 12. Run Automated Tests

To run the project tests:

```bash
pytest -q tests
```

The tests check important application and pipeline functionality. They do not establish clinical accuracy.

## 13. Results and Visualizations

The repository includes evaluation artifacts such as:

- Confusion matrix.
- Normalized confusion matrix.
- ROC curves.
- Classification report.
- Training curves.
- Dataset report.
- Test metrics.

These can be viewed directly in the `results/` directory.

## 14. Limitations

- The model is not clinically validated.
- Predictions are based on individual 2D OCT images without patient history or other clinical information.
- Performance may vary across datasets, imaging devices and clinical settings.
- The model always selects one of the four supported classes.
- Softmax confidence scores are not necessarily calibrated probabilities.
- Grad-CAM visualizations are approximate explanations, not medical evidence.

## 15. Future Improvements

- Patient-level cross-validation.
- External dataset validation.
- Confidence calibration and out-of-distribution detection.
- Comparison with additional CNN architectures.
- Further evaluation with qualified ophthalmologists.

## 16. Dataset Citation

Please acknowledge the original dataset contributors when using the OCT2017 dataset.

Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images*. Mendeley Data, Version 3.

https://doi.org/10.17632/rscbjbr9sj.3

## 17. Author

**Ritesh Bakare**

GitHub: https://github.com/riteshbakare17

Project Repository: https://github.com/riteshbakare17/OCT-Eye-Disease-Classification

---

## Medical Disclaimer

This project is developed for academic and educational purposes only. It is not a medical device, has not been clinically validated, and must not be used as a substitute for professional medical advice, diagnosis or treatment.
