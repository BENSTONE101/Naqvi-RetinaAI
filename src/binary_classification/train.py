import os
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from src.binary_classification.dataset_loader import (
    load_binary_metadata,
    split_binary_dataset
)
from src.binary_classification.preprocessing import preprocess_image
from src.binary_classification.model import build_binary_model


# Training configuration
BATCH_SIZE = 32
EPOCHS = 10

MODEL_DIR = "models/binary_classification"
MODEL_PATH = os.path.join(MODEL_DIR, "best_binary_model.keras")

os.makedirs(MODEL_DIR, exist_ok=True)


def create_dataset(dataframe, training=False):
    image_paths = dataframe["image_path"].values
    labels = dataframe["binary_label"].values.astype(np.float32)

    def load_image(path, label):
        image = tf.numpy_function(
            preprocess_image,
            [path],
            tf.float32
        )

        image.set_shape((64, 64, 3))

        return image, label

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def train_model():
    print("Loading binary classification dataset...")

    df = load_binary_metadata()
    train_df, val_df, test_df = split_binary_dataset(df)

    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(val_df)}")
    print(f"Testing images: {len(test_df)}")

    train_dataset = create_dataset(train_df, training=True)
    val_dataset = create_dataset(val_df)

    # Calculate class weights
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_df["binary_label"].values
    )

    class_weight_dict = {
        0: class_weights[0],
        1: class_weights[1]
    }

    print("\nClass weights:", class_weight_dict)

    model = build_binary_model()

    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1
        )
    ]

    print("\nStarting binary classification training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks
    )

    print("\nTraining completed!")
    print("Best model saved at:", MODEL_PATH)

    return history


if __name__ == "__main__":
    train_model()