"""
Evaluate the trained ResNet50 model on the held-out test dataset.
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.data.dataset_loader import load_metadata, split_dataset
from src.models.train import create_tf_dataset


MODEL_PATH = "models/fine_tuned_resnet50.keras"
FIGURE_DIRECTORY = "figures"

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def evaluate_model():
    """Evaluate the saved model using the untouched test split."""

    os.makedirs(FIGURE_DIRECTORY, exist_ok=True)

    print("Loading test dataset...")
    dataframe = load_metadata()
    _, _, test_df = split_dataset(dataframe)

    print(f"Test images: {len(test_df)}")

    test_dataset = create_tf_dataset(test_df)

    print("Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Generating predictions...")
    probabilities = model.predict(test_dataset)
    predictions = np.argmax(probabilities, axis=1)

    actual_labels = test_df["diagnosis"].values

    accuracy = accuracy_score(actual_labels, predictions)
    precision = precision_score(
        actual_labels, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        actual_labels, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        actual_labels, predictions, average="macro", zero_division=0
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1-score:    {f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(
        classification_report(
            actual_labels,
            predictions,
            labels=[0, 1, 2, 3, 4],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        actual_labels,
        predictions,
        labels=[0, 1, 2, 3, 4]
    )

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Diabetic Retinopathy - Confusion Matrix")
    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIRECTORY, "confusion_matrix.png"
    )
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(f"\nConfusion matrix saved to: {figure_path}")
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate_model()
