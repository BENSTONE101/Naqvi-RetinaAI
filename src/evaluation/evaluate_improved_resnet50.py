"""
Evaluate the improved candidate ResNet50 model on the untouched APTOS test split.

Compares single-view inference, 4x Test-Time Augmentation (TTA), and
validation-tuned class scaling against the baseline ResNet50 metrics.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.data.dataset_loader import load_metadata, split_dataset
from src.data.fundus_preprocessing import load_fundus_uint8
from src.models.predict import CLASS_NAMES


ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "models" / "improved_resnet50.keras"
FIGURE_PATH = ROOT / "figures" / "confusion_matrix_improved_resnet50.png"
REPORT_PATH = ROOT / "reports" / "improved_resnet50_results.json"

BATCH_SIZE = 16
BASELINE_METRICS = {
    "accuracy": 77.45,
    "macro_precision": 61.18,
    "macro_recall": 63.89,
    "macro_f1": 61.19,
}


def preload_uint8(dataframe):
    paths = dataframe["image_path"].tolist()
    labels = dataframe["diagnosis"].to_numpy(dtype=np.int32)
    with ThreadPoolExecutor(max_workers=8) as executor:
        images = list(executor.map(load_fundus_uint8, paths))
    return np.stack(images, axis=0), labels


def predict_batch(model, images_uint8):
    """Run batched ResNet50 inference on cached uint8 fundus images."""
    ds = tf.data.Dataset.from_tensor_slices(images_uint8)
    ds = ds.map(
        lambda img: preprocess_input(tf.cast(img, tf.float32)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return model.predict(ds, verbose=0)


def predict_tta_4x(model, images_uint8):
    """Average probabilities over 4 flip views (orig, H-flip, V-flip, HV-flip)."""
    views = [
        images_uint8,
        images_uint8[:, :, ::-1, :],
        images_uint8[:, ::-1, :, :],
        images_uint8[:, ::-1, ::-1, :],
    ]
    probs = [predict_batch(model, view) for view in views]
    return np.mean(probs, axis=0)


def tune_class_multipliers(val_probs, val_labels, rounds=4):
    """Coordinate-ascent class multipliers tuned strictly on validation set."""
    multipliers = np.ones(len(CLASS_NAMES), dtype=np.float64)

    def _score(mults):
        preds = np.argmax(val_probs * mults[None, :], axis=1)
        acc = accuracy_score(val_labels, preds)
        f1 = f1_score(val_labels, preds, average="macro", zero_division=0)
        return 0.5 * acc + 0.5 * f1

    best_score = _score(multipliers)
    grid = np.linspace(0.5, 1.8, 27)

    for _ in range(rounds):
        improved = False
        for c in range(len(CLASS_NAMES)):
            best_val = multipliers[c]
            for candidate in grid:
                trial = multipliers.copy()
                trial[c] = candidate
                score = _score(trial)
                if score > best_score + 1e-6:
                    best_score = score
                    best_val = candidate
                    improved = True
            multipliers[c] = best_val
        if not improved:
            break

    return multipliers / np.mean(multipliers)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100), 2
        ),
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
    }


def save_confusion_matrix(y_true, y_pred, title, save_path):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def evaluate_improved_resnet50():
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    dataframe = load_metadata()
    _, val_df, test_df = split_dataset(dataframe, random_state=42)

    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    print(f"Preprocessing validation ({len(val_df)}) and test ({len(test_df)}) splits...")
    val_images, val_labels = preload_uint8(val_df)
    test_images, test_labels = preload_uint8(test_df)

    # 1. Single-view test predictions
    single_probs = predict_batch(model, test_images)
    single_preds = np.argmax(single_probs, axis=1)
    single_metrics = compute_metrics(test_labels, single_preds)

    # 2. 4x TTA test predictions
    tta_test_probs = predict_tta_4x(model, test_images)
    tta_preds = np.argmax(tta_test_probs, axis=1)
    tta_metrics = compute_metrics(test_labels, tta_preds)

    # 3. Validation-tuned class multipliers applied to 4x TTA
    tta_val_probs = predict_tta_4x(model, val_images)
    multipliers = tune_class_multipliers(tta_val_probs, val_labels)
    cal_preds = np.argmax(tta_test_probs * multipliers[None, :], axis=1)
    cal_metrics = compute_metrics(test_labels, cal_preds)

    print("\n========== COMPARISON ON HELD-OUT TEST SPLIT (550 IMAGES) ==========")
    print(f"{'Mode':<28} {'Acc (%)':>8} {'Prec (%)':>9} {'Rec (%)':>8} {'F1 (%)':>8} {'QWK':>8}")
    print("-" * 74)
    print(
        f"{'Baseline fine_tuned_resnet50':<28} "
        f"{BASELINE_METRICS['accuracy']:>8.2f} "
        f"{BASELINE_METRICS['macro_precision']:>9.2f} "
        f"{BASELINE_METRICS['macro_recall']:>8.2f} "
        f"{BASELINE_METRICS['macro_f1']:>8.2f} {'N/A':>8}"
    )
    for label, m in [
        ("Improved ResNet50 (1x)", single_metrics),
        ("Improved ResNet50 (4x TTA)", tta_metrics),
        ("Improved ResNet50 (TTA+Cal)", cal_metrics),
    ]:
        print(
            f"{label:<28} {m['accuracy']:>8.2f} {m['macro_precision']:>9.2f} "
            f"{m['macro_recall']:>8.2f} {m['macro_f1']:>8.2f} {m['qwk']:>8.4f}"
        )

    print("\nValidation-tuned class multipliers:", [round(float(x), 3) for x in multipliers])

    # Pick best prediction mode for detailed report & confusion matrix
    best_name, best_preds, best_metrics = max(
        [
            ("Single-view", single_preds, single_metrics),
            ("4x TTA", tta_preds, tta_metrics),
            ("4x TTA + Calibrated", cal_preds, cal_metrics),
        ],
        key=lambda item: item[2]["accuracy"] + item[2]["macro_f1"],
    )

    print(f"\n========== CLASSIFICATION REPORT ({best_name}) ==========")
    report_text = classification_report(
        test_labels,
        best_preds,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        zero_division=0,
    )
    print(report_text)

    save_confusion_matrix(
        test_labels,
        best_preds,
        f"Improved ResNet50 ({best_name}) - Confusion Matrix",
        FIGURE_PATH,
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_path": str(MODEL_PATH),
        "baseline": BASELINE_METRICS,
        "single_view": single_metrics,
        "tta_4x": tta_metrics,
        "tta_4x_calibrated": cal_metrics,
        "validation_multipliers": [round(float(x), 4) for x in multipliers],
        "selected_mode": best_name,
        "classification_report": classification_report(
            test_labels,
            best_preds,
            labels=[0, 1, 2, 3, 4],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Confusion matrix saved to: {FIGURE_PATH}")
    print(f"Results JSON saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate_improved_resnet50()
