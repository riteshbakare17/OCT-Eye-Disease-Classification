"""Matplotlib helpers that save training curves, confusion matrices and ROC curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers/Colab/Windows)
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: dict, finetune_start: int | None, path: Path) -> None:
    """Accuracy and loss for training vs validation, with the fine-tuning start marked."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(epochs, history[key], marker="o", label=f"Training {key}")
        ax.plot(epochs, history[f"val_{key}"], marker="o", label=f"Validation {key}")
        if finetune_start:
            ax.axvline(finetune_start + 0.5, color="grey", linestyle="--",
                       label="Fine-tuning starts")
        ax.set_title(f"{title}: training vs validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path,
                          normalize: bool = False) -> None:
    """Heat-map of the confusion matrix (counts, or row-normalised fractions)."""
    matrix = cm.astype(float)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(class_names)), labels=class_names)
    ax.set_yticks(range(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else " (counts)"))
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = f"{matrix[i, j]:.2f}" if normalize else f"{int(matrix[i, j])}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, probabilities: np.ndarray,
                    class_names: list[str], path: Path) -> None:
    """One-vs-rest ROC curve per class."""
    from sklearn.metrics import auc, roc_curve
    fig, ax = plt.subplots(figsize=(6, 5))
    for index, name in enumerate(class_names):
        binary = (y_true == index).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            continue
        fpr, tpr, _ = roc_curve(binary, probabilities[:, index])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (one-vs-rest)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
