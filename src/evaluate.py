"""Final evaluation on the held-out test set (380 images, never used in training).

Saves to results/:
  test_metrics.json         accuracy, per-class report, timing
  confusion_matrix.png
  training_curves.png
  test_predictions.csv      every test image with true / predicted label
  failure_cases.png         grid of wrong predictions

Run:  python src/evaluate.py --run run2

The chosen model (best on VALIDATION accuracy, see choose_model.py) is
models/ecosort_mobilenetv2.keras.
"""

import csv
import json
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from config import CLASSES, DATA_DIR, MODEL_DIR, RESULTS_DIR
from data import make_dataset, read_split
from predict import predict_image


def plot_curves(run, stage1_epochs=10):
    with open(RESULTS_DIR / f"training_history_{run}.json") as fh:
        h = json.load(fh)
    epochs = range(1, len(h["accuracy"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, h["accuracy"], label="train")
    ax[0].plot(epochs, h["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy")
    ax[1].plot(epochs, h["loss"], label="train")
    ax[1].plot(epochs, h["val_loss"], label="validation")
    ax[1].set_title("Loss")
    for a in ax:
        a.axvline(stage1_epochs + 0.5, color="gray", ls="--", lw=1)
        a.set_xlabel("epoch")
        a.legend()
    ax[0].text(stage1_epochs + 0.7, min(h["val_accuracy"]), "fine-tuning starts", color="gray", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=150)


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion matrix, test set (n=380)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)


def plot_failures(rows, n=12):
    wrong = [r for r in rows if r["true"] != r["pred"]]
    wrong.sort(key=lambda r: -r["conf"])  # most confident mistakes first
    wrong = wrong[:n]
    cols = 4
    fig, axes = plt.subplots((len(wrong) + cols - 1) // cols, cols, figsize=(12, 3.2 * ((len(wrong) + cols - 1) // cols)))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, wrong):
        ax.imshow(Image.open(DATA_DIR / r["path"]))
        ax.set_title(f"true: {r['true']}\npred: {r['pred']} ({r['conf']:.0%})", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "failure_cases.png", dpi=120)


def main(run):
    model = keras.models.load_model(MODEL_DIR / "ecosort_mobilenetv2.keras")

    # 1) accuracy on the whole test set (batched)
    probs = model.predict(make_dataset("test"), verbose=0)
    paths, y_true = read_split("test")
    y_pred = probs.argmax(1)
    acc = float((y_pred == np.array(y_true)).mean())
    print(f"Test accuracy: {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))

    # 2) timing: one image at a time, like the app does it (open file -> answer)
    model.predict(np.zeros((1, 224, 224, 3)), verbose=0)  # warm-up, first call is slow
    times = []
    for p in paths[:100]:
        t0 = time.perf_counter()
        predict_image(model, p)
        times.append(time.perf_counter() - t0)
    timing = {"images_timed": len(times), "mean_seconds": float(np.mean(times)),
              "max_seconds": float(np.max(times)),
              "hardware": f"{platform.processor() or platform.machine()}, CPU only, {platform.system()}"}
    print("Timing:", timing)

    rows = []
    for p, t, pr, pb in zip(paths, y_true, y_pred, probs):
        rows.append({"path": p.split("dataset-resized/")[-1], "true": CLASSES[t],
                     "pred": CLASSES[pr], "conf": float(pb[pr])})
    with open(RESULTS_DIR / "test_predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "true", "pred", "conf"])
        w.writeheader()
        w.writerows(rows)

    with open(RESULTS_DIR / "test_metrics.json", "w") as fh:
        json.dump({"test_accuracy": acc, "n_test": len(y_true), "timing": timing,
                   "confusion_matrix": cm.tolist(), "classes": CLASSES,
                   "per_class": {c: report[c] for c in CLASSES}}, fh, indent=1)

    plot_curves(run)
    plot_confusion(cm)
    plot_failures(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run2", help="which training history to plot")
    main(ap.parse_args().run)
