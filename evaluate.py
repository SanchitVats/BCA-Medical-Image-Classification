"""
evaluate.py
Evaluates a trained model on the test split, saves metrics, a confusion matrix,
and Grad-CAM overlays for correct and incorrect predictions.

Usage:
    python evaluate.py --dataset xray --backbone MobileNetV3Small
    python evaluate.py --dataset derma --backbone EfficientNetB0 --gradcam-samples 20

Educational use only. Not a medical device.
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    DATA_DIR, MODELS_DIR, LOGS_DIR, DATASETS, IMG_SIZE, BATCH_SIZE,
    BACKBONES, SEED
)
from gradcam import (
    find_last_conv_layer, load_image, to_model_input,
    make_gradcam_heatmap, overlay_heatmap
)
from preprocessing import get_preprocessing

DISCLAIMER = ("Educational use only. Not a medical device; outputs must not be "
              "used for diagnosis or health decisions.")


def get_test_generator(dataset_key, backbone):
    classes = DATASETS[dataset_key]["classes"]
    datagen = ImageDataGenerator(preprocessing_function=get_preprocessing(backbone))
    return datagen.flow_from_directory(
        DATA_DIR / dataset_key / "test",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=False,
    )


def get_filepaths(gen):
    if hasattr(gen, "filepaths"):
        return list(gen.filepaths)
    return [str(Path(gen.directory) / f) for f in gen.filenames]


def per_class_auc(y_true, probs, n_classes):
    """One-vs-rest ROC-AUC per class (None if a class is missing from the test set)."""
    aucs = []
    for c in range(n_classes):
        pos = (y_true == c).astype(int)
        if pos.sum() == 0 or pos.sum() == len(pos):
            aucs.append(None)
        else:
            aucs.append(float(roc_auc_score(pos, probs[:, c])))
    return aucs


def save_confusion_matrix(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 3))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_gradcam_figure(img, overlay, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    axes[0].imshow(img)
    axes[0].set_title("Original")
    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=6, style="italic")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_gradcam(model, backbone, dataset_key, classes, filepaths,
                y_true, y_pred, probs, n_samples):
    layer_name = find_last_conv_layer(model)
    print(f"Grad-CAM layer: {layer_name}")
    out_root = LOGS_DIR / "gradcam"
    (out_root / "correct").mkdir(parents=True, exist_ok=True)
    (out_root / "incorrect").mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    correct_idx = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]]
    wrong_idx = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    rng.shuffle(correct_idx)
    # most confident mistakes first: these are the most informative to inspect
    wrong_idx.sort(key=lambda i: -probs[i, y_pred[i]])

    for group, idxs in (("correct", correct_idx[:n_samples]),
                        ("incorrect", wrong_idx[:n_samples])):
        for i in idxs:
            img = load_image(filepaths[i], IMG_SIZE)
            batch = to_model_input(img, backbone)
            heat, _ = make_gradcam_heatmap(batch, model, layer_name,
                                           class_index=int(y_pred[i]))
            overlay = overlay_heatmap(img, heat)
            title = (f"True: {classes[y_true[i]]} | Predicted: {classes[y_pred[i]]} "
                     f"({probs[i, y_pred[i]]:.0%})")
            name = f"{dataset_key}_{backbone}_{Path(filepaths[i]).stem}_{group}.png"
            save_gradcam_figure(img, overlay, title, out_root / group / name)
        print(f"Saved {len(idxs)} {group} Grad-CAM images")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["xray", "derma"], required=True)
    parser.add_argument("--backbone", default="MobileNetV3Small", choices=BACKBONES)
    parser.add_argument("--gradcam-samples", type=int, default=12,
                        help="Grad-CAM images per group (correct / incorrect)")
    args = parser.parse_args()

    dataset_key, backbone = args.dataset, args.backbone
    classes = DATASETS[dataset_key]["classes"]
    model_path = MODELS_DIR / f"{dataset_key}_{backbone}.keras"
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}\nTrain it first with train_model.py")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(model_path, compile=False)
    gen = get_test_generator(dataset_key, backbone)

    probs = model.predict(gen, verbose=1)
    y_true = gen.classes
    y_pred = np.argmax(probs, axis=1)

    # ---- metrics ----
    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0
    )
    print("\n" + classification_report(
        y_true, y_pred, labels=list(range(len(classes))),
        target_names=classes, zero_division=0))

    aucs = per_class_auc(y_true, probs, len(classes))
    valid_aucs = [a for a in aucs if a is not None]
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    print("ROC-AUC per class:",
          {c: (round(a, 3) if a is not None else "n/a") for c, a in zip(classes, aucs)})
    print(f"Macro ROC-AUC: {macro_auc:.3f}")

    # ---- confusion matrix ----
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_path = LOGS_DIR / f"{dataset_key}_{backbone}_confusion_matrix.png"
    save_confusion_matrix(cm, classes, cm_path, f"{dataset_key} / {backbone}")
    print("Saved:", cm_path)

    # ---- per-class table ----
    rows = []
    for c, auc in zip(classes, aucs):
        rows.append({"class": c,
                     "precision": report[c]["precision"],
                     "recall": report[c]["recall"],
                     "f1": report[c]["f1-score"],
                     "support": report[c]["support"],
                     "roc_auc": auc})
    pd.DataFrame(rows).to_csv(
        LOGS_DIR / f"{dataset_key}_{backbone}_per_class.csv", index=False)

    # ---- comparison table across backbones (one row per dataset+backbone) ----
    summary = {
        "dataset": dataset_key, "backbone": backbone,
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "macro_roc_auc": macro_auc,
        "test_images": len(y_true),
    }
    results_path = LOGS_DIR / "results.csv"
    if results_path.exists():
        df = pd.read_csv(results_path)
        df = df[~((df["dataset"] == dataset_key) & (df["backbone"] == backbone))]
        df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    else:
        df = pd.DataFrame([summary])
    df.to_csv(results_path, index=False)
    print("Updated:", results_path)

    # ---- Grad-CAM ----
    run_gradcam(model, backbone, dataset_key, classes, get_filepaths(gen),
                y_true, y_pred, probs, args.gradcam_samples)

    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()