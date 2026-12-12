"""
Fine-tune the final ResNet50 block for diabetic retinopathy grading.
"""

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.data.dataset_loader import load_metadata, split_dataset
from src.models.train import create_tf_dataset


BASE_MODEL_PATH = "models/best_resnet50.keras"
FINE_TUNED_MODEL_PATH = "models/fine_tuned_resnet50.keras"

EPOCHS = 15
LEARNING_RATE = 1e-5


def finetune_model():
    """Fine-tune the final convolutional block of ResNet50."""

    print("Loading baseline model...")
    model = tf.keras.models.load_model(BASE_MODEL_PATH)

    # Locate the pretrained ResNet50 backbone.
    base_model = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "resnet50" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not locate the ResNet50 backbone.")

    # Unfreeze the backbone, then selectively freeze earlier layers.
    base_model.trainable = True

    for layer in base_model.layers:
        layer.trainable = (
            layer.name.startswith("conv5_")
            and not isinstance(layer, tf.keras.layers.BatchNormalization)
        )

    trainable_layers = [
        layer.name for layer in base_model.layers if layer.trainable
    ]

    print(f"Trainable backbone layers: {len(trainable_layers)}")
    print("Fine-tuning block: conv5")

    # Recompile with a much smaller learning rate.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Loading training and validation data...")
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

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            FINE_TUNED_MODEL_PATH,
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

    print("Starting fine-tuning...")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights
    )

    model.save(FINE_TUNED_MODEL_PATH)

    print(f"Fine-tuned model saved to: {FINE_TUNED_MODEL_PATH}")

    return history


if __name__ == "__main__":
    finetune_model()
