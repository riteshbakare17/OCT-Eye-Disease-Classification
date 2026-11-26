"""Train the OCT classifier (MobileNetV3Large transfer learning, two stages).

Examples (run from the project folder):
    python train_model.py                 # full training on dataset/
    python train_model.py --quick         # small CPU-friendly run (500 images/class)
    python train_model.py --max-per-class 2000 --head-epochs 4 --finetune-epochs 4

Stage 1 - "feature extraction": the pretrained backbone is FROZEN; only the new
          4-class head learns (fast, safe, uses ImageNet knowledge as-is).
Stage 2 - "fine-tuning": the top backbone layers are UNFROZEN and trained with a
          very small learning rate so the features adapt to retinal OCT images
          without destroying what was learned from ImageNet.

The TEST set is never touched here. Use evaluate_model.py for that.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from tensorflow import keras

import config
from model import build_model, compile_model, count_parameters, unfreeze_top_layers
from reporting import plot_training_curves
from utils import (compute_class_weights, get_environment_info, list_images, make_dataset,
                   save_json, set_seed)
from validate_dataset import check_structure

HISTORY_KEYS = ("loss", "accuracy", "val_loss", "val_accuracy")

# Because unreadable files are skipped (ignore_errors), the number of batches is not
# known in advance. Keras then runs until the data ends and prints this warning at the
# end of every epoch. All batches ARE used, so the warning is safe to hide.
warnings.filterwarnings("ignore", message="Your input ran out of data")
warnings.filterwarnings("ignore", message="`shuffle=True` was passed")
warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the OCT eye-disease classifier.")
    p.add_argument("--data-dir", type=Path, default=config.DATASET_DIR)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--head-epochs", type=int, default=None)
    p.add_argument("--finetune-epochs", type=int, default=None)
    p.add_argument("--max-per-class", type=int, default=None,
                   help="use at most N training images per class (reproducible subset)")
    p.add_argument("--quick", action="store_true",
                   help="CPU-friendly run: 500 images/class, 3+2 epochs (unless overridden)")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                   help="'none' is only for offline code tests (the model will not learn well)")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args(argv)
    if args.quick:
        args.max_per_class = args.max_per_class or 500
        args.head_epochs = args.head_epochs or 3
        args.finetune_epochs = args.finetune_epochs if args.finetune_epochs is not None else 2
    args.head_epochs = args.head_epochs if args.head_epochs is not None else config.HEAD_EPOCHS
    args.finetune_epochs = (args.finetune_epochs if args.finetune_epochs is not None
                            else config.FINETUNE_EPOCHS)
    return args


def run_stage(model, name, epochs, learning_rate, train_ds, val_ds, patience,
              checkpoint_path: Path, reduce_lr: bool = False) -> dict:
    """Compile, fit with early stopping + checkpointing, reload the best weights."""
    compile_model(model, learning_rate)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience),
        keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_loss",
                                        save_best_only=True, save_weights_only=True),
    ]
    if reduce_lr:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                           patience=1, min_lr=1e-7))
    print(f"\n=== {name}: up to {epochs} epochs, learning rate {learning_rate} ===")
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks, verbose=2)
    if checkpoint_path.is_file():
        model.load_weights(str(checkpoint_path))   # go back to the best epoch
    return {k: [float(v) for v in history.history[k]] for k in HISTORY_KEYS
            if k in history.history}


def best_epoch(history: dict) -> dict:
    index = int(np.argmin(history["val_loss"]))
    return {"epoch_in_stage": index + 1, "val_loss": history["val_loss"][index],
            "val_accuracy": history["val_accuracy"][index]}


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    env = get_environment_info()
    print("Environment:", env)
    if not env["gpu_devices"]:
        print("NOTE: no GPU detected - training runs on CPU and can be slow. "
              "Consider --quick, or Google Colab (see README).")

    report = check_structure(args.data_dir)
    if report["errors"]:
        for error in report["errors"]:
            print("ERROR:", error)
        print("Fix the dataset first (python validate_dataset.py).")
        return 1

    val_cap = max(1, args.max_per_class // 3) if args.max_per_class else None
    train_paths, train_labels = list_images(args.data_dir / "train", max_per_class=args.max_per_class)
    val_paths, val_labels = list_images(args.data_dir / "val", max_per_class=val_cap)
    train_counts, class_weights = compute_class_weights(train_labels)
    val_counts = np.bincount(val_labels, minlength=config.NUM_CLASSES).tolist()
    print("Train images per class", dict(zip(config.CLASS_NAMES, train_counts)))
    print("Val images per class  ", dict(zip(config.CLASS_NAMES, val_counts)))
    used_weights = None if args.no_class_weights else class_weights
    print("Class weights:", {config.CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()},
          "(used)" if used_weights else "(NOT used)")

    train_ds = make_dataset(train_paths, train_labels, args.batch_size, training=True,
                            augment=True, class_weights=used_weights)
    val_ds = make_dataset(val_paths, val_labels, args.batch_size, training=False)

    model = build_model(weights=None if args.weights == "none" else "imagenet")
    print("Parameters (backbone frozen):", count_parameters(model))

    ckpt_dir = args.models_dir / "checkpoints"
    started = time.time()

    # ---- Stage 1: train the new head only -------------------------------
    stage1 = run_stage(model, "Stage 1 (frozen backbone)", args.head_epochs,
                       config.LEARNING_RATE_HEAD, train_ds, val_ds,
                       config.EARLY_STOP_PATIENCE_HEAD, ckpt_dir / "stage1_best.weights.h5")
    stage2 = {k: [] for k in HISTORY_KEYS}
    trainable_backbone_layers = 0

    # ---- Stage 2: fine-tune the top backbone layers ----------------------
    if args.finetune_epochs > 0:
        trainable_backbone_layers = unfreeze_top_layers(model, config.FINETUNE_LAST_N_LAYERS)
        print(f"Unfroze {trainable_backbone_layers} backbone layers (BatchNorm stays frozen). "
              f"Parameters now: {count_parameters(model)}")
        stage2 = run_stage(model, "Stage 2 (fine-tuning)", args.finetune_epochs,
                           config.LEARNING_RATE_FINETUNE, train_ds, val_ds,
                           config.EARLY_STOP_PATIENCE_FINETUNE,
                           ckpt_dir / "stage2_best.weights.h5", reduce_lr=True)
        # Keep fine-tuned weights only if they truly beat stage 1 on validation loss.
        if min(stage2["val_loss"]) >= min(stage1["val_loss"]):
            print("Fine-tuning did not improve validation loss; using stage 1 weights.")
            model.load_weights(str(ckpt_dir / "stage1_best.weights.h5"))
            chosen = "stage1"
        else:
            chosen = "stage2"
    else:
        chosen = "stage1"

    history = {k: stage1[k] + stage2[k] for k in HISTORY_KEYS}
    finetune_start = len(stage1["loss"]) if stage2["loss"] else None
    elapsed_minutes = round((time.time() - started) / 60, 2)

    # ---- Save everything -------------------------------------------------
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.models_dir / config.MODEL_FILENAME)
    save_json(history, args.results_dir / "training_history.json")
    plot_training_curves(history, finetune_start, args.results_dir / "training_curves.png")

    metadata = {
        "project": "Human Eye Disease Classification from Retinal OCT Images",
        "created": datetime.now().isoformat(timespec="seconds"),
        "class_names": config.CLASS_NAMES,
        "class_indices": {n: i for i, n in enumerate(config.CLASS_NAMES)},
        "input_shape": list(config.INPUT_SHAPE),
        "preprocessing": ("Raw 0-255 RGB pixels, bilinear resize to 224x224. Rescaling to "
                          "[-1, 1] happens INSIDE the MobileNetV3 backbone."),
        "backbone": "MobileNetV3Large",
        "pretrained_weights": args.weights,
        "seed": args.seed,
        "environment": env,
        "parameters": count_parameters(model),
        "training": {
            "batch_size": args.batch_size,
            "head_epochs_max": args.head_epochs,
            "finetune_epochs_max": args.finetune_epochs,
            "epochs_run_stage1": len(stage1["loss"]),
            "epochs_run_stage2": len(stage2["loss"]),
            "learning_rate_head": config.LEARNING_RATE_HEAD,
            "learning_rate_finetune": config.LEARNING_RATE_FINETUNE,
            "trainable_backbone_layers_in_finetuning": trainable_backbone_layers,
            "dropout": config.DROPOUT_RATE,
            "max_images_per_class": args.max_per_class,
            "class_weights_used": used_weights is not None,
            "weights_chosen_from": chosen,
            "best_validation_epoch": best_epoch(stage1 if chosen == "stage1" else stage2),
            "training_minutes": elapsed_minutes,
        },
        "data": {
            "train_images_per_class": dict(zip(config.CLASS_NAMES, train_counts)),
            "val_images_per_class": dict(zip(config.CLASS_NAMES, val_counts)),
            "class_weights": {config.CLASS_NAMES[k]: v for k, v in class_weights.items()},
        },
    }
    save_json(metadata, args.models_dir / config.METADATA_FILENAME)
    print(f"\nSaved model to {args.models_dir / config.MODEL_FILENAME}")
    print(f"Saved curves/history to {args.results_dir}")
    print("Next: python evaluate_model.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
