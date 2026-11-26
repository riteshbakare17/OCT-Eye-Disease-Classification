"""Streamlit smoke tests using Streamlit's AppTest (no browser needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_dependency_error_distinguishes_application_control_block():
    import app

    message = app.dependency_error_message(
        ImportError("DLL load failed: An Application Control policy has blocked this file.")
    )
    assert "Reinstalling packages will not resolve a policy block" in message
    assert "system administrator" in message


@pytest.mark.parametrize("class_name", ["CNV", "DME", "DRUSEN"])
def test_abnormal_oct_classes_are_grouped_as_possible_abnormalities(class_name):
    from recommendation import is_abnormal_oct_prediction

    assert is_abnormal_oct_prediction(class_name)


def test_normal_oct_class_is_not_grouped_as_abnormal():
    from recommendation import is_abnormal_oct_prediction

    assert not is_abnormal_oct_prediction("NORMAL")


@pytest.mark.parametrize("page", ["Home", "Dataset and Model", "Model Evaluation", "About"])
def test_static_pages_render_without_exception(page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_identification_page_without_model_shows_clear_error():
    model_path = Path(__file__).resolve().parents[1] / "models" / "oct_mobilenetv3.keras"
    if model_path.is_file():
        pytest.skip("A trained model is present in this workspace.")

    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Disease Identification").run()
    assert not at.exception, at.exception
    assert any("Trained model not found" in e.value for e in at.error)
