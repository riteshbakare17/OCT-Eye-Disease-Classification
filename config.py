"""Central configuration for the OCT eye-disease classification project.

Every other module imports its constants from here, so image size, class
names and file locations are defined in exactly ONE place.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project folder, so they work on Windows/Mac/Linux)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_FILENAME = "oct_mobilenetv3.keras"
METADATA_FILENAME = "model_metadata.json"

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
# ORDER MATTERS: index 0 -> CNV, 1 -> DME, 2 -> DRUSEN, 3 -> NORMAL.
# This is also the order stored in model_metadata.json and checked on load.
CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
NUM_CLASSES = len(CLASS_NAMES)
SPLITS = ("train", "val", "test")

IMAGE_SIZE = (224, 224)          # (height, width) fed to the network
INPUT_SHAPE = IMAGE_SIZE + (3,)  # grayscale OCT is replicated to 3 channels

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png")
MAX_UPLOAD_MB = 10
MIN_IMAGE_SIDE = 64              # reject tiny images in the web app

# --------------------------------------------------------------------------
# Training hyper-parameters (can be overridden on the command line)
# --------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 32
BACKBONE_NAME = "mobilenetv3_backbone"   # used by train, inference and Grad-CAM
DROPOUT_RATE = 0.3

HEAD_EPOCHS = 5            # stage 1: backbone frozen, train new classifier only
FINETUNE_EPOCHS = 8        # stage 2: unfreeze top backbone layers
LEARNING_RATE_HEAD = 1e-3
LEARNING_RATE_FINETUNE = 1e-5
FINETUNE_LAST_N_LAYERS = 30

EARLY_STOP_PATIENCE_HEAD = 2
EARLY_STOP_PATIENCE_FINETUNE = 3

# Web app: warn when the top probability is below this value
LOW_CONFIDENCE_THRESHOLD = 0.60
