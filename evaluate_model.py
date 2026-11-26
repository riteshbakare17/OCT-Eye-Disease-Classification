"""Evaluate the trained model on the held-out TEST set and save reports/plots.

Usage:
    python evaluate_model.py
    python evaluate_model.py --max-per-class 300     # quick check on a subset

Outputs in results/: test_metrics.json, classification_report.txt/.json,
confusion_matrix.png/.csv, confusion_matrix_normalized.png, roc_curves.png
All numbers are computed from your own model and your own test images.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, roc_auc_score)

import config
from inference import IncompatibleModelError, ModelNotFoundError, load_model_and_metadata
from reporting import plot_confusion_matrix, plot_roc_curves
from utils import list_images, make_dataset, save_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate the model on the test split.")
    p.add_argument("--data-dir", type=Path, default=config.DATASET_DIR)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--max-per-class", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        model, metadata = load_model_and_metadata(args.models_dir)
    except (ModelNotFoundError, IncompatibleModelError) as exc:
        print("ERROR:", exc)
        return 1

    class_names = metadata["class_names"]
    paths, labels = list_images(args.data_dir / "test", class_names,
                                max_per_class=args.max_per_class)
    if not paths:
        print(f"ERROR: no test images found in {args.data_dir / 'test'}")
        return 1
    print(f"Evaluating on {len(paths)} test images...")

    # Single pass so images, labels and predictions are always aligned.
    dataset = make_dataset(paths, labels, args.batch_size, training=False)
    y_true, probabilities = [], []
    for images, targets in dataset:
        probabilities.append(np.asarray(model(images, training=False)))
        y_true.append(targets.numpy())
    y_true = np.concatenate(y_true)
    probabilities = np.concatenate(probabilities)
    y_pred = probabilities.argmax(axis=1)
    label_ids = list(range(len(class_names)))

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    report_dict = classification_report(y_true, y_pred, labels=label_ids,
                                        target_names=class_names, output_dict=True,
                                        zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=label_ids,
                                        target_names=class_names, digits=4, zero_division=0)

    metrics = {
        "test_images_evaluated": int(len(y_true)),
        "images_per_class": {n: int((y_true == i).sum()) for i, n in enumerate(class_names)},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "loss": float(log_loss(y_true, probabilities, labels=label_ids)),
        "macro_precision": report_dict["macro avg"]["precision"],
        "macro_recall": report_dict["macro avg"]["recall"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "per_class": {n: {k: report_dict[n][k] for k in ("precision", "recall", "f1-score", "support")}
                      for n in class_names},
        "subset_used": args.max_per_class is not None,
    }
    try:
        metrics["roc_auc_macro_ovr"] = float(roc_auc_score(
            y_true, probabilities, multi_class="ovr", average="macro", labels=label_ids))
    except ValueError as exc:       # e.g. a class missing from the test subset
        metrics["roc_auc_macro_ovr"] = None
        metrics["roc_auc_note"] = f"not computed: {exc}"

    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out / "test_metrics.json")
    save_json(report_dict, out / "classification_report.json")
    (out / "classification_report.txt").write_text(report_text, encoding="utf-8")
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(class_names), comments="")
    plot_confusion_matrix(cm, class_names, out / "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, out / "confusion_matrix_normalized.png", normalize=True)
    plot_roc_curves(y_true, probabilities, class_names, out / "roc_curves.png")

    print("\n" + report_text)
    print(f"Test accuracy: {metrics['accuracy']:.4f}   Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Reports and plots saved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
