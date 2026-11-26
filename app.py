"""Streamlit web app: Human Eye Disease Classification from Retinal OCT Images.

Run with:   streamlit run app.py
The app never trains a model. It loads models/oct_mobilenetv3.keras (created by
train_model.py) once and caches it.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
import recommendation as rec
from utils_io import load_json

st.set_page_config(page_title="OCT Eye Disease Classification", layout="wide")

st.html("""
<style>
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.18);
    }
    h1 {
        letter-spacing: -0.035em;
        line-height: 1.15;
    }
    h2, h3 {
        letter-spacing: -0.015em;
    }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.88rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }
    [data-testid="stFileUploader"] section {
        border-radius: 14px;
    }
    .stButton > button {
        border-radius: 10px;
        transition: transform 120ms ease, border-color 120ms ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }
</style>
""")

PAGES = ["Home", "Dataset and Model", "Disease Identification", "Model Evaluation", "About"]


# --------------------------------------------------------------------------
# Cached helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model (first time only)...")
def load_cached_model():
    """Load the model once per server process. Exceptions are NOT cached, so the
    app picks the model up as soon as it exists."""
    from inference import load_model_and_metadata  # imports TensorFlow lazily
    return load_model_and_metadata()


def read_metadata() -> dict | None:
    return load_json(config.MODELS_DIR / config.METADATA_FILENAME)


def read_results(name: str):
    return load_json(config.RESULTS_DIR / name)


def show_disclaimer() -> None:
    st.info(rec.DISCLAIMER)


def show_embedded_image(image: Image.Image | np.ndarray, caption: str) -> None:
    """Render an image inline, without relying on Streamlit's /media endpoint."""
    if isinstance(image, Image.Image):
        display_image = image.convert("RGB")
    else:
        display_image = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    display_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    image_buffer = io.BytesIO()
    display_image.save(image_buffer, format="PNG")
    image_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")
    safe_caption = html.escape(caption)
    st.html(
        f'<figure style="margin:0">'
        f'<img src="data:image/png;base64,{image_data}" alt="{safe_caption}" '
        f'style="display:block;max-width:100%;height:auto">'
        f'<figcaption style="margin-top:0.5rem;color:var(--text-color);'
        f'font-size:0.875rem">{safe_caption}</figcaption>'
        f'</figure>'
    )


def dependency_error_message(exc: ImportError) -> str:
    if "Application Control policy has blocked this file" in str(exc):
        return (
            "Windows Application Control blocked TensorFlow's native DLL. "
            "Reinstalling packages will not resolve a policy block. Ask your "
            "system administrator to review the blocked file and approve the "
            "Python/TensorFlow environment, or use an organization-approved "
            "environment. Other app pages do not require TensorFlow."
        )
    return f"A required library is missing: {exc}. Run `pip install -r requirements.txt`."


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_home() -> None:
    st.title("Retinal OCT Classification")
    st.caption("Human Eye Disease Prediction | Deep Learning Lab project")
    show_disclaimer()

    st.subheader("From scan to explanation")
    workflow = [
        ("01. Upload", "Choose a retinal OCT image in JPG, JPEG or PNG format."),
        ("02. Predict", "The model compares the scan with four learned OCT classes."),
        ("03. Explain", "Review the class scores and Grad-CAM visualization."),
    ]
    columns = st.columns(3)
    for column, (title, description) in zip(columns, workflow):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.write(description)

    st.header("Overview")
    st.write(
        "This project uses a convolutional neural network (CNN) to classify retinal "
        "Optical Coherence Tomography (OCT) images into four categories: CNV, DME, "
        "DRUSEN and NORMAL. It also produces Grad-CAM heat-maps that show which parts "
        "of the image influenced the model's decision."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Problem statement")
        st.write(
            "OCT scans are interpreted manually by specialists, which is time-consuming. "
            "Research on automatic image analysis asks whether deep learning can "
            "recognise common retinal patterns in OCT images. This project explores "
            "that question as a learning exercise; it does not claim clinical usefulness."
        )
        st.subheader("Objectives")
        st.markdown(
            "- Build a four-class OCT image classifier with transfer learning.\n"
            "- Evaluate it honestly on a separate test set (accuracy, precision, recall, F1, confusion matrix).\n"
            "- Explain predictions with Grad-CAM.\n"
            "- Deliver a simple, reproducible web demonstration."
        )
    with col2:
        st.subheader("What is retinal OCT?")
        st.write(
            "Optical Coherence Tomography uses light waves to capture cross-sectional "
            "pictures of the retina, the light-sensitive layer at the back of the eye. "
            "It shows the retinal layers in fine detail, so fluid, swelling or deposits "
            "can be seen without any invasive procedure."
        )
        st.subheader("Technology stack")
        st.markdown(
            "- Python, TensorFlow / Keras\n"
            "- MobileNetV3Large (transfer learning)\n"
            "- NumPy, Pillow, scikit-learn, Matplotlib, pandas\n"
            "- Streamlit (web interface)"
        )


def page_dataset_model() -> None:
    st.title("Dataset and Model")

    st.header("Dataset classes")
    rows = [{"Class": name, "Meaning": info["full_name"]} for name, info in rec.CLASS_INFO.items()]
    st.table(pd.DataFrame(rows))
    st.markdown(
        "Expected folder layout: `dataset/{train,val,test}/{CNV,DME,DRUSEN,NORMAL}/`. "
        "The project is designed for the public Kermany et al. retinal OCT dataset "
        "(see the README for download instructions and licence notes)."
    )

    st.header("Model architecture")
    st.code(
        "Input image 224 x 224 x 3 (raw 0-255 pixels)\n"
        "  -> MobileNetV3Large backbone (ImageNet pretrained, no original classifier)\n"
        "     output: 7 x 7 x 960 feature map\n"
        "  -> Global Average Pooling  (960 values)\n"
        "  -> Dropout (30%)\n"
        "  -> Dense layer, 4 units, softmax  (probabilities for CNV, DME, DRUSEN, NORMAL)",
        language="text",
    )
    st.write(f"Input size: **{config.IMAGE_SIZE[0]} x {config.IMAGE_SIZE[1]} x 3**. "
             f"Output: **{config.NUM_CLASSES} class probabilities**.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What is a CNN?")
        st.write(
            "A convolutional neural network slides small filters over an image to detect "
            "edges, textures and shapes. Early layers find simple patterns; deeper layers "
            "combine them into complex ones. Pooling shrinks the image so later layers see "
            "a wider area."
        )
    with col2:
        st.subheader("What is transfer learning?")
        st.write(
            "Instead of learning from scratch, we start from a network already trained on "
            "millions of everyday images (ImageNet). Its early filters are reusable. We "
            "first train only a new 4-class output layer, then gently fine-tune the top "
            "backbone layers on OCT images. This needs less data and time."
        )

    st.header("Training information")
    metadata = read_metadata()
    if metadata is None:
        st.info("No trained model metadata found yet. Train the model with "
                "`python train_model.py`; its real settings and dataset counts will appear here.")
        return
    training, data = metadata.get("training", {}), metadata.get("data", {})
    st.write(f"Model created: {metadata.get('created', 'unknown')}  |  "
             f"Pretrained weights: {metadata.get('pretrained_weights', 'unknown')}")
    if training.get("max_images_per_class"):
        st.warning(f"This model was trained on a SUBSET of at most "
                   f"{training['max_images_per_class']} images per class.")
    counts = pd.DataFrame({"Training images": data.get("train_images_per_class", {}),
                           "Validation images": data.get("val_images_per_class", {}),
                           "Class weight": data.get("class_weights", {})})
    st.table(counts)
    st.write(
        f"Epochs run: stage 1 = {training.get('epochs_run_stage1')}, "
        f"stage 2 (fine-tuning) = {training.get('epochs_run_stage2')}. "
        f"Weights kept from: {training.get('weights_chosen_from')}. "
        f"Batch size: {training.get('batch_size')}."
    )


def page_identify() -> None:
    st.title("Disease Identification")
    show_disclaimer()
    st.info(
        "Upload a retinal OCT scan. This demo groups CNV, DME and DRUSEN as possible "
        "abnormal patterns, and NORMAL as no abnormal pattern detected. It does not "
        "interpret ordinary eye photographs or detect every eye disease."
    )

    # Imported here so the other pages work even if TensorFlow has a problem.
    try:
        import inference
    except ImportError as exc:
        st.error(dependency_error_message(exc))
        return

    try:
        model, metadata = load_cached_model()
    except inference.ModelNotFoundError as exc:
        st.error(str(exc))
        return
    except inference.IncompatibleModelError as exc:
        st.error(f"Model problem: {exc}")
        return

    InvalidImageError = inference.InvalidImageError
    colour_warning = inference.colour_warning
    predict = inference.predict
    validate_uploaded_image = inference.validate_uploaded_image

    uploaded = st.file_uploader("Upload a retinal OCT image (JPG, JPEG or PNG)",
                                type=[e.lstrip(".") for e in config.ALLOWED_EXTENSIONS])
    if uploaded is None:
        st.write("Upload an image to begin.")
        return

    file_bytes = uploaded.getvalue()
    try:
        image = validate_uploaded_image(file_bytes, uploaded.name)
    except InvalidImageError as exc:
        st.error(str(exc))
        return

    warning = colour_warning(image)
    if warning:
        st.warning(warning)

    file_key = hashlib.sha256(file_bytes).hexdigest()
    show_cam = st.checkbox("Show Grad-CAM explanation", value=True)

    last = st.session_state.get("last")
    if not last or last["key"] != file_key:
        with st.spinner("Analysing image..."):
            result = predict(model, metadata, image)
        last = {"key": file_key, "result": result, "cam": None, "cam_error": None}
        st.session_state["last"] = last

    if show_cam and last["cam"] is None and last["cam_error"] is None:
        try:
            from gradcam import generate_gradcam
            last["cam"] = generate_gradcam(
                model, image, last["result"]["predicted_index"])
        except Exception as exc:                          # heat-map is optional
            last["cam_error"] = str(exc)

    result = last["result"]
    st.header("Prediction result")
    with st.container(border=True):
        if rec.is_abnormal_oct_prediction(result["predicted_class"]):
            st.warning("Possible abnormal OCT pattern")
        else:
            st.success("NORMAL pattern predicted")
        col_a, col_b = st.columns([2, 1])
        col_a.metric("Predicted category", result["predicted_class"])
        col_b.metric("Model confidence", f"{result['confidence'] * 100:.1f}%")
    if result["confidence"] < config.LOW_CONFIDENCE_THRESHOLD:
        st.warning("Confidence is low: the model is uncertain about this image.")
    st.caption(rec.EXPLANATION_NOTE)

    st.subheader("Scores for each class")
    st.caption("Scores are model outputs, not calibrated probabilities or a diagnosis.")
    for class_name, probability in sorted(
        result["probabilities"].items(), key=lambda item: item[1], reverse=True
    ):
        label_col, bar_col, score_col = st.columns([1.1, 5, 0.8])
        label_col.markdown(f"**{class_name}**")
        bar_col.progress(float(probability))
        score_col.markdown(f"**{probability * 100:.1f}%**")

    if show_cam:
        st.subheader("Image explanation")
        if last["cam"] is not None:
            with st.container(border=True):
                left, right = st.columns(2)
                with left:
                    show_embedded_image(image, "Original OCT scan")
                with right:
                    show_embedded_image(
                        last["cam"]["overlay"],
                        "Grad-CAM overlay (red = more influence on the model)")
            st.caption("Grad-CAM is a model explanation, not a verified disease location. "
                       "It has low resolution and can highlight irrelevant regions.")
        else:
            st.warning(f"Grad-CAM could not be generated for this image ({last['cam_error']}).")

    info = rec.get_class_info(result["predicted_class"])
    with st.expander(f"About this category: {info['full_name']}", expanded=True):
        st.write(info["summary"])
        st.markdown("**Features that can appear on OCT:**\n" +
                    "\n".join(f"- {item}" for item in info["oct_features"]))
        st.write(info["note"])


def page_evaluation() -> None:
    st.title("Model Evaluation")
    metrics = read_results("test_metrics.json")
    if metrics is None and not (config.RESULTS_DIR / "training_curves.png").is_file():
        st.info("No evaluation results found yet. After training, run "
                "`python evaluate_model.py`. This page only shows files that exist.")
        return

    if metrics:
        st.header("Held-out test-set results")
        if metrics.get("subset_used"):
            st.warning("These metrics were computed on a SUBSET of the test set.")
        cols = st.columns(3)
        cols[0].metric("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        cols[1].metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        cols[2].metric("Test images", f"{metrics['test_images_evaluated']:,}")
        auc_value = metrics.get("roc_auc_macro_ovr")
        details = st.columns(2)
        details[0].metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")
        details[1].metric("Macro ROC-AUC", f"{auc_value:.3f}" if auc_value is not None else "n/a")
        table = pd.DataFrame(metrics["per_class"]).T.rename(columns={"f1-score": "f1"})
        st.subheader("Per-class precision, recall and F1")
        st.table(table.round(4))
        st.caption("Good test numbers do not make the model clinically useful.")

    charts = [
        ("confusion_matrix.png", "Confusion matrix"),
        ("confusion_matrix_normalized.png", "Normalised confusion matrix"),
        ("roc_curves.png", "ROC curves"),
        ("training_curves.png", "Training and validation curves"),
    ]
    available_charts = [
        (config.RESULTS_DIR / filename, title)
        for filename, title in charts
        if (config.RESULTS_DIR / filename).is_file()
    ]
    for start in range(0, len(available_charts), 2):
        columns = st.columns(2)
        for column, (path, title) in zip(columns, available_charts[start:start + 2]):
            with column:
                with st.container(border=True):
                    st.subheader(title)
                    with Image.open(path) as chart:
                        show_embedded_image(chart.copy(), title)

    report_path = config.RESULTS_DIR / "classification_report.txt"
    if report_path.is_file():
        with st.expander("Full classification report"):
            st.code(report_path.read_text(encoding="utf-8"), language="text")

    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **Accuracy**: share of all images classified correctly.\n"
            "- **Precision** (per class): of the images the model labelled as this class, how many really were.\n"
            "- **Recall** (per class): of the images that truly belong to this class, how many the model found.\n"
            "- **F1-score**: one number combining precision and recall (their harmonic mean).\n"
            "- **Confusion matrix**: table of true class (rows) vs predicted class (columns)."
        )


def page_about() -> None:
    st.title("About")
    show_disclaimer()
    st.header("Problem statement")
    st.write("Manually reading large numbers of OCT scans takes time. This project investigates "
             "whether a CNN can classify four retinal OCT categories from images alone.")
    st.header("Objectives")
    st.markdown("- Apply transfer learning with a CNN.\n- Evaluate with proper train/validation/test splits.\n"
                "- Add Grad-CAM explanations.\n- Present the work in a web interface.")
    st.header("Methodology")
    st.markdown(
        "1. Validate the dataset folders and check for patient overlap between splits.\n"
        "2. Resize images to 224 x 224; mild augmentation (training only).\n"
        "3. Stage 1: train a new classifier head on a frozen MobileNetV3Large.\n"
        "4. Stage 2: fine-tune the top backbone layers with a small learning rate.\n"
        "5. Early stopping and checkpointing on validation loss; class weights for imbalance.\n"
        "6. Evaluate once on the held-out test set; explain predictions with Grad-CAM."
    )
    st.header("Architecture")
    st.write("MobileNetV3Large (ImageNet pretrained) -> Global Average Pooling -> Dropout -> Dense(4, softmax).")
    st.header("Limitations")
    st.markdown(
        "- Not clinically validated; not a diagnostic tool.\n"
        "- Single 2D OCT slices only, no patient history or other tests.\n"
        "- The model always outputs one of four classes, even for unrelated images.\n"
        "- Only one device type and a limited set of hospitals are in the public dataset, so results may not transfer.\n"
        "- Public-dataset splits may leak near-identical images from the same patient between sets.\n"
        "- Grad-CAM is a coarse explanation and is not verified against expert annotations."
    )
    st.header("Future scope")
    st.markdown("- Patient-level splits and external validation.\n- Calibrated probabilities and out-of-distribution detection.\n"
                "- Comparison with other architectures.\n- Collaboration with clinicians for proper evaluation.")


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
st.sidebar.title("Navigation")
selection = st.sidebar.radio("Go to", PAGES)
st.sidebar.caption("Educational project. Not for medical use.")

{"Home": page_home,
 "Dataset and Model": page_dataset_model,
 "Disease Identification": page_identify,
 "Model Evaluation": page_evaluation,
 "About": page_about}[selection]()
