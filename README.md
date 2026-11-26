# Human Eye Disease Classification from Retinal OCT Images Using Deep Learning

A Deep Learning Lab mini-project. A CNN (MobileNetV3Large, transfer learning) classifies retinal
**OCT** images into **CNV, DME, DRUSEN, NORMAL**, explains predictions with **Grad-CAM**, and is
presented in a **Streamlit** web app.

> **Medical disclaimer.** This is an educational project. It is not a medical device, has not been
> clinically validated, and must never be used to diagnose or rule out an eye disease.

---

## Quick start (the short version)

> New to this? Read **RUN_GUIDE.md** first: it has the exact click-by-click steps (Colab training, then the Windows app).

1. Install Python 3.10, 3.11 or 3.12 and run `pip install -r requirements.txt` (details in section 10).
2. Download the dataset and arrange it as `dataset/train|val|test/<class>/` (section 11).
3. Check it: `python validate_dataset.py`
4. Train: `python train_model.py --quick` (small CPU run) or `python train_model.py` (full run; a GPU, e.g. Google Colab, is strongly recommended).
5. Evaluate: `python evaluate_model.py`
6. Launch the app: `streamlit run app.py`

No dataset or trained model is included in this repository. You must download the data and train
the model yourself; the app shows a clear message until `models/oct_mobilenetv3.keras` exists.

---

## 1. Abstract
Optical Coherence Tomography (OCT) produces cross-sectional images of the retina. This project
fine-tunes an ImageNet-pretrained MobileNetV3Large to classify four categories of retinal OCT
images. It follows a two-stage transfer-learning procedure, uses class weights for the imbalanced
classes, evaluates on a held-out test set (accuracy, per-class precision/recall/F1, confusion
matrix, ROC-AUC), and uses Grad-CAM to visualise which image regions influenced a prediction.

## 2. Problem statement
Reading large numbers of OCT scans manually is time-consuming. The project asks whether a
convolutional neural network can learn to separate four common OCT categories from images alone,
and how reliably it does so on unseen scans.

## 3. Objectives
- Build a four-class OCT classifier with transfer learning (TensorFlow/Keras).
- Use consistent preprocessing for training, validation, testing and inference.
- Evaluate honestly on a separate test set and report real numbers only.
- Explain predictions with Grad-CAM and discuss its limits.
- Provide a clean, reproducible Streamlit demonstration.

## 4. Existing system and proposed system
**Existing (the uploaded GitHub project)** - audit findings:
- The model used `MobileNetV3Large(include_top=True, classes=1000)` and put a 4-unit layer *on top of
  the 1000-class ImageNet output* (a softmax feeding another layer), and trained every layer from epoch 1.
- No early stopping, checkpointing, seed or class weights; the last epoch was used.
- Model files inconsistent (`.h5` in one notebook, `.keras` in the app); class names were taken from
  `os.listdir` (order not guaranteed) or hard-coded.
- The app reloaded the model on every click, leaked temp files, accepted any file type, showed no
  confidence values, and contained overclaiming text (e.g. "increasing diagnostic accuracy").
- `recommendation.py` gave drug names, numeric targets and rigid follow-up schedules.

**Proposed (this project):**
- `include_top=False` backbone + global pooling + dropout + a 4-unit softmax head.
- Two-stage training (frozen backbone, then limited fine-tuning), early stopping, checkpoints,
  class weights, fixed seed.
- One shared preprocessing/inference path; class order saved in `models/model_metadata.json` and verified on load.
- Dataset validation including a **patient-overlap check**, and a script to build a patient-level validation split.
- Evaluation pipeline, Grad-CAM, cached-model Streamlit app, educational (not prescriptive) text.

## 5. Dataset description and source
The project is designed for the public retinal OCT dataset of **Kermany et al.** ("Identifying
Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", *Cell*, 2018). It contains
labelled OCT B-scans (Spectralis OCT) in four classes: CNV, DME, DRUSEN, NORMAL. Filenames follow
`DISEASE-<patientID>-<imageNumber>.jpeg`.

**Where to get it (check the access terms/licence on the page you use):**
- Mendeley Data: search for *"Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images"* (Kermany, Zhang, Goldbaum).
- Kaggle mirror: search for *"Retinal OCT Images (optical coherence tomography)"* (the dataset commonly referred to as Kermany2018 / OCT2017).

**Size:** the OCT2017 collection is commonly described as 84,495 images. The copy used in the
original notebook contained 109,310 images across train/val/test, so different copies exist.
**Treat any number as unverified until `python validate_dataset.py` prints the counts of YOUR copy.**
That report is saved to `results/dataset_report.json`.

**Important data-quality note.** The original OCT2017 download, as far as we know, has a very small validation folder
and consecutive B-scans from one patient look alike. Random image-level splitting inflates test
accuracy (see *"Inflation of test accuracy due to data leakage in deep learning-based classification
of OCT images"*, Scientific Data, 2022). That is why this project includes
`validate_dataset.py` (patient-overlap check) and `make_patient_split.py` (whole-patient validation split).
If patient IDs cannot be parsed from the filenames of your copy, patient-level separation
**cannot be verified** and you should say so in your report.

## 6. System requirements
| Item | Requirement |
|---|---|
| OS | Windows 10/11 (also works on Linux/macOS) |
| Python | 3.10, 3.11 or 3.12 (TensorFlow 2.16 supports 3.9-3.12) |
| Disk | A few GB for the dataset plus the trained model (~tens of MB) |

## 7. Software and hardware requirements
- Software: see `requirements.txt` (TensorFlow 2.16.2, Keras 3, NumPy, Pillow, scikit-learn, Matplotlib, pandas, Streamlit).
- Hardware: any modern laptop runs the **app**. **Training** on CPU works but is slow; use `--quick`.
  Native Windows TensorFlow has no GPU support after version 2.10, so for a GPU use **Google Colab**
  (free GPU runtime; `notebooks/Train_on_Colab.ipynb`) or WSL2 with CUDA.
- The first training run downloads ImageNet weights, so it needs an internet connection.

## 8. Architecture and workflow
```
Dataset (train / val / test)
   -> validate_dataset.py          (structure, counts, patient overlap)
   -> train_model.py               (stage 1: head only, stage 2: fine-tune top layers)
   -> models/oct_mobilenetv3.keras + model_metadata.json + results/training_curves.png
   -> evaluate_model.py            (test set: report, confusion matrix, ROC-AUC)
   -> app.py  (uses inference.py + gradcam.py + recommendation.py)
```
Files: `config.py` (all constants), `utils.py` (preprocessing and data pipeline), `model.py`,
`inference.py`, `gradcam.py`, `reporting.py` (plots), `recommendation.py` (educational text),
`tests/` (automatic checks), `notebooks/`.

## 9. Model explanation
```
Input 224x224x3 (raw 0-255 pixels)
 -> MobileNetV3Large backbone (ImageNet weights, include_top=False, built-in rescaling) -> 7x7x960
 -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(4, softmax)
```
- **Transfer learning:** reuse features learned on ImageNet; train a new head, then gently fine-tune.
- **Why MobileNetV3Large:** small and fast (about 3 million backbone parameters), so it is practical
  for a student machine, and it is a strong pretrained feature extractor.
- **Stage 1** (frozen backbone, learning rate 1e-3) then **Stage 2** (top 30 backbone layers unfrozen,
  BatchNorm layers kept frozen, learning rate 1e-5). Fine-tuning comes second so that the random
  new head does not send large, damaging gradients into pretrained layers.
- **Loss/optimizer:** sparse categorical cross-entropy, Adam.
- **Imbalance:** "balanced" class weights `total / (4 x class_count)` on the training set.
- **Augmentation (training only):** about 5 degrees rotation, 5% shifts, 10% zoom, mild contrast. No vertical flips.
- **Preprocessing:** bilinear resize to 224x224, RGB. MobileNetV3 rescales pixels internally, so
  nothing else normalises them (the same `utils.resize_image` is used everywhere).
- **Grad-CAM:** uses the backbone's final 7x7x960 feature map and the gradient of the class score.

## 10. Installation (Windows)
```bat
:: 1. Install Python 3.10-3.12 from python.org (tick "Add Python to PATH")
cd human-eye-disease-prediction
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If `pip install tensorflow` fails, check `python --version` (must be 3.9-3.12, 64-bit).

## 11. Dataset setup
1. Download and unzip the dataset (section 5). The download usually has `train/`, `test/` (and a tiny `val/`).
2. **Recommended:** build the final folders with a patient-level validation split:
   ```bat
   python make_patient_split.py --source "C:\path\to\OCT2017" --output dataset --val-fraction 0.1
   ```
   (`--mode move` avoids duplicating files.) Alternatively copy the folders by hand so you get:
   ```
   dataset/train/{CNV,DME,DRUSEN,NORMAL}/   dataset/val/{...}/   dataset/test/{...}/
   ```
3. Validate:
   ```bat
   python validate_dataset.py
   python validate_dataset.py --check-images --check-duplicates   :: slower, optional
   ```
   Read the "Patient-level check" line. If it reports shared patients, your test accuracy may be optimistic.

## 12. Model training commands
```bat
python train_model.py --quick                  :: 500 images/class, 3+2 epochs (CPU friendly)
python train_model.py --max-per-class 3000     :: bigger subset
python train_model.py                          :: full training (use a GPU, e.g. Colab)
```
Options: `--head-epochs`, `--finetune-epochs`, `--batch-size`, `--no-class-weights`, `--seed`.
Outputs: `models/oct_mobilenetv3.keras`, `models/model_metadata.json`,
`results/training_curves.png`, `results/training_history.json`.
The model is **not** retrained when the app starts.

## 13. Evaluation commands
```bat
python evaluate_model.py
```
Writes to `results/`: `test_metrics.json`, `classification_report.txt/.json`,
`confusion_matrix.png`, `confusion_matrix_normalized.png`, `confusion_matrix.csv`, `roc_curves.png`.

## 14. Streamlit launch command
```bat
streamlit run app.py
```

## 15. Expected application workflow
1. **Home / Dataset and Model / About** - project explanation (no model needed).
2. **Disease Identification** - upload a JPG/PNG OCT image -> validation -> preview -> click **Predict**
   -> predicted class, confidence for all four classes, bar chart, original vs Grad-CAM, educational description.
3. **Model Evaluation** - shows only the files that exist in `results/`.

## 16. Actual evaluation results
**No results are included.** Run the training and evaluation commands, then copy the values from
`results/test_metrics.json` and the plots into your report. Template:

| Metric | Your value |
|---|---|
| Test accuracy | _fill after running_ |
| Macro F1 | _fill after running_ |
| Per-class F1 (CNV / DME / DRUSEN / NORMAL) | _fill after running_ |
| Macro ROC-AUC | _fill after running_ |
| Training set used (full or `--max-per-class N`) | _fill_ |

Report whether you trained on the full data or a subset. Do not quote numbers from the original
GitHub project as your own results.

## 17. Limitations
- Not clinically validated; not a diagnostic tool.
- 2D single slices only; no patient history, no other tests.
- The classifier always picks one of four classes, even for unrelated images (the app only warns about clearly coloured images).
- Public data come from limited centres and one device type; performance on other scanners is unknown.
- Possible patient-level leakage depending on how the dataset copy was split.
- Softmax confidence is not a calibrated probability of being correct.
- Grad-CAM is coarse (7x7) and not validated against expert annotations.
- Automatic tests in this repository use random noise images and check code paths only, not accuracy.

## 18. Future scope
Patient-level cross-validation, external validation on another dataset, calibration and
out-of-distribution detection, comparison with other backbones (EfficientNet, ResNet, ViT), segmentation of
fluid regions, and evaluation together with clinicians.

## 19. Ethical considerations and medical disclaimer
Medical AI can cause harm if over-trusted. This project is for learning only: it is not validated,
may be biased by the data it was trained on, and cannot replace a qualified ophthalmologist. Only use
data you are allowed to use, respect the dataset licence/terms, never upload real patient images to
public services, and never present the accuracy as proof of clinical usefulness.

---

## Running the automatic tests
```bat
pytest -q tests
```
The tests create **tiny random-noise images** in a temporary folder and build the network without
pretrained weights. They check that the code runs and shapes are correct (preprocessing, dataset
validation, patient split, training/evaluation scripts, inference, Grad-CAM, app pages). They do
not measure accuracy and do not use real medical images.
Last run by the author of this package: 14 passed, TensorFlow-CPU 2.16.2, Keras 3.15.1, Streamlit 1.60.0, Python 3.12 (Linux).

## Credits
Adapted from an existing public GitHub OCT classification project (add the original repository link here).
Dataset: Kermany et al., *Cell* 2018.
