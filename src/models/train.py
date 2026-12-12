"""
Training pipeline for the ResNet50 diabetic retinopathy classifier.
"""

import os
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from src.data.dataset_loader import load_metadata, split_dataset
from src.data.preprocessing import load_and_preprocess_image
from src.models.resnet_model import build_resnet50_model


BATCH_SIZE = 8
EPOCHS = 20
MODEL_DIRECTORY = "models"
MODEL_PATH = os.path.join(MODEL_DIRECTORY, "best_resnet50.keras")


def create_tf_dataset(dataframe, training=False):
    """Create a TensorFlow dataset from image paths and labels."""

    image_paths = dataframe["image_path"].values
    labels = dataframe["diagnosis"].values.astype(np.int32)

    def generator():
        for image_path, label in zip(image_paths, labels):
            image = load_and_preprocess_image(image_path)
            yield image, label

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(384, 384, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32)
        )
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def train_model():
    """Train ResNet50 using stratified training and validation data."""

    os.makedirs(MODEL_DIRECTORY, exist_ok=True)

    dataframe = load_metadata()
    train_df, validation_df, _ = split_dataset(dataframe)

    train_dataset = create_tf_dataset(train_df, training=True)
    validation_dataset = create_tf_dataset(validation_df)

    classes = np.unique(train_df["diagnosis"])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["diagnosis"]
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }

    model = build_resnet50_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )

    model.save(MODEL_PATH)

    print(f"Best model saved to: {MODEL_PATH}")

    return history


if __name__ == "__main__":
    train_model()
