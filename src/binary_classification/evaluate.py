import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.binary_classification.dataset_loader import (
    load_binary_metadata,
    split_binary_dataset
)
from src.binary_classification.train import create_dataset


MODEL_PATH = "models/binary_classification/best_binary_model.keras"
FIGURE_DIR = "figures/binary_classification"

os.makedirs(FIGURE_DIR, exist_ok=True)


def evaluate_model():
    print("Loading test dataset...")

    df = load_binary_metadata()
    _, _, test_df = split_binary_dataset(df)

    test_dataset = create_dataset(test_df)

    print("Loading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Generating predictions...")

    probabilities = model.predict(test_dataset)

    predictions = (probabilities.ravel() >= 0.5).astype(int)

    true_labels = test_df["binary_label"].values

    # Calculate evaluation metrics
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)

    print("\n========== TEST RESULTS ==========")
    print(f"Test Accuracy:  {accuracy:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test Recall:    {recall:.4f}")
    print(f"Test F1-Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            true_labels,
            predictions,
            target_names=["No DR", "DR"]
        )
    )

    # Confusion matrix
    cm = confusion_matrix(true_labels, predictions)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["No DR", "DR"],
        yticklabels=["No DR", "DR"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Binary DR Classification - Confusion Matrix")

    plt.tight_layout()

    figure_path = os.path.join(
        FIGURE_DIR,
        "confusion_matrix.png"
    )

    plt.savefig(figure_path, dpi=300)
    plt.close()

    print("\nConfusion matrix saved at:", figure_path)


if __name__ == "__main__":
    evaluate_model()