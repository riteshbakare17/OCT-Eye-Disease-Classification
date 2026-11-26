"""Code-path tests using TINY RANDOM-NOISE images in a temporary folder.

These tests check that the code runs and tensor shapes are right. They say
NOTHING about model accuracy: the images are not medical images, and the model
is built without pretrained weights so no download is needed.

Run:  pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


def _make_fake_dataset(root: Path, per_class: int = 4, splits_patients=True):
    rng = np.random.default_rng(0)
    patient = 1000
    for split in config.SPLITS:
        for name in config.CLASS_NAMES:
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                patient += 1
                pixels = rng.integers(0, 255, (96, 128), dtype=np.uint8)
                Image.fromarray(pixels, mode="L").save(folder / f"{name}-{patient}-{i}.jpeg")


@pytest.fixture(scope="module")
def trained_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    _make_fake_dataset(root / "dataset")
    import train_model
    code = train_model.main([
        "--data-dir", str(root / "dataset"), "--models-dir", str(root / "models"),
        "--results-dir", str(root / "results"), "--weights", "none",
        "--head-epochs", "1", "--finetune-epochs", "1", "--batch-size", "4"])
    assert code == 0
    return root


def test_validate_dataset_ok_and_detects_missing(tmp_path):
    import validate_dataset
    _make_fake_dataset(tmp_path / "dataset")
    assert validate_dataset.main(["--data-dir", str(tmp_path / "dataset"),
                                  "--results-dir", str(tmp_path / "r"),
                                  "--check-images", "--check-duplicates"]) == 0
    import shutil
    shutil.rmtree(tmp_path / "dataset" / "val" / "DME")
    assert validate_dataset.main(["--data-dir", str(tmp_path / "dataset"),
                                  "--results-dir", str(tmp_path / "r")]) == 1


def test_patient_leakage_is_detected(tmp_path):
    import validate_dataset
    _make_fake_dataset(tmp_path / "dataset")
    src = next((tmp_path / "dataset" / "train" / "CNV").iterdir())
    (tmp_path / "dataset" / "test" / "CNV" / src.name).write_bytes(src.read_bytes())
    result = validate_dataset.check_patient_leakage(tmp_path / "dataset")
    assert result["patients_in_multiple_splits"] >= 1


def test_model_shapes():
    from model import build_model
    model = build_model(weights=None)
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, config.NUM_CLASSES)
    out = np.asarray(model(np.zeros((2, 224, 224, 3), dtype="float32"), training=False))
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)


def test_preprocessing_is_identical_for_file_and_pil(tmp_path):
    from utils import load_image_file, pil_to_model_input
    path = tmp_path / "x.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (80, 100), dtype=np.uint8)).save(path)
    a = load_image_file(str(path)).numpy()
    b = pil_to_model_input(Image.open(path))[0]
    assert a.shape == b.shape == (224, 224, 3)
    assert np.abs(a - b).max() < 1e-3
    assert 0.0 <= a.min() and a.max() <= 255.0


def test_training_outputs_exist(trained_project):
    for rel in ("models/oct_mobilenetv3.keras", "models/model_metadata.json",
                "results/training_curves.png", "results/training_history.json"):
        assert (trained_project / rel).is_file(), rel


def test_inference_gradcam_and_evaluation(trained_project):
    import evaluate_model
    from gradcam import generate_gradcam
    from inference import load_model_and_metadata, predict, validate_uploaded_image
    model, metadata = load_model_and_metadata(trained_project / "models")
    assert metadata["class_names"] == config.CLASS_NAMES
    sample = next((trained_project / "dataset" / "test" / "CNV").iterdir())
    image = validate_uploaded_image(sample.read_bytes(), sample.name)
    result = predict(model, metadata, image)
    assert set(result["probabilities"]) == set(config.CLASS_NAMES)
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-4
    cam = generate_gradcam(model, image)
    assert cam["overlay"].shape == (image.size[1], image.size[0], 3)
    assert cam["heatmap"].shape == (7, 7)
    code = evaluate_model.main(["--data-dir", str(trained_project / "dataset"),
                                "--models-dir", str(trained_project / "models"),
                                "--results-dir", str(trained_project / "results"),
                                "--batch-size", "4"])
    assert code == 0
    for rel in ("test_metrics.json", "classification_report.txt", "confusion_matrix.png",
                "confusion_matrix_normalized.png"):
        assert (trained_project / "results" / rel).is_file(), rel


def test_missing_model_gives_clear_error(tmp_path):
    from inference import ModelNotFoundError, load_model_and_metadata
    with pytest.raises(ModelNotFoundError):
        load_model_and_metadata(tmp_path)


def test_upload_validation_rejects_bad_files():
    from inference import InvalidImageError, validate_uploaded_image
    with pytest.raises(InvalidImageError):
        validate_uploaded_image(b"not an image", "scan.jpg")
    with pytest.raises(InvalidImageError):
        validate_uploaded_image(b"abc", "scan.txt")
    with pytest.raises(InvalidImageError):
        validate_uploaded_image(b"", "scan.png")


def test_patient_level_split_has_no_overlap(tmp_path):
    import make_patient_split
    import validate_dataset
    source = tmp_path / "source"
    rng = np.random.default_rng(5)
    for split, count in (("train", 40), ("test", 6)):
        for name in config.CLASS_NAMES:
            folder = source / split / name
            folder.mkdir(parents=True)
            for i in range(count):
                # 4 images per patient so that whole-patient grouping is exercised
                patient = (500 if split == "train" else 9000) + i // 4
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8), mode="L").save(
                    folder / f"{name}-{patient}-{i}.jpeg")
    out = tmp_path / "dataset"
    assert make_patient_split.main(["--source", str(source), "--output", str(out),
                                    "--val-fraction", "0.2"]) == 0
    result = validate_dataset.check_patient_leakage(out)
    assert result["verifiable"] and result["patients_in_multiple_splits"] == 0
    assert validate_dataset.check_structure(out)["errors"] == []
    assert len(list((out / "val" / "CNV").iterdir())) >= 8
