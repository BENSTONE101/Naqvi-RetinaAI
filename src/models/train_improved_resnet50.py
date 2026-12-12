"""
Candidate improved two-stage ResNet50 training pipeline for APTOS 2019.

Saves strictly to a separate model path (models/improved_resnet50.keras) so
existing trained models remain untouched.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.data.dataset_loader import load_metadata, split_dataset
from src.data.fundus_preprocessing import IMAGE_SIZE, load_fundus_uint8


ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "models" / "improved_resnet50.keras"

NUM_CLASSES = 5
BATCH_SIZE = 16
STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 30
SEED = 42


def configure_runtime():
    """Enable GPU memory growth, mixed precision, and deterministic seeds."""
    tf.keras.utils.set_random_seed(SEED)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print(f"TensorFlow {tf.__version__} | GPUs: {len(gpus)} | Policy: {tf.keras.mixed_precision.global_policy().name}")


def preload_split_uint8(dataframe, split_name):
    """Preprocess a dataset split once in parallel and cache as compact uint8."""
    paths = dataframe["image_path"].tolist()
    labels = dataframe["diagnosis"].to_numpy(dtype=np.int32)

    print(f"Preprocessing {len(paths)} {split_name} images...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        images = list(executor.map(load_fundus_uint8, paths))

    images_arr = np.stack(images, axis=0)
    print(
        f"Cached {split_name}: shape={images_arr.shape}, "
        f"RAM={images_arr.nbytes / (1024 ** 2):.1f} MB"
    )
    return images_arr, labels


def compute_soft_class_weights(labels, power=0.5):
    """Compute softened inverse-frequency class weights normalized to mean 1.0."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    raw_weights = (len(labels) / (NUM_CLASSES * counts)) ** power
    raw_weights = raw_weights / np.mean(raw_weights)
    return {int(i): float(w) for i, w in enumerate(raw_weights)}


def augment_fundus(image_float):
    """Apply retinal-safe spatial and mild photometric augmentations."""
    image = tf.image.random_flip_left_right(image_float)
    image = tf.image.random_flip_up_down(image)

    # Random 90-degree rotation (lossless, preserves retinal fine lesions)
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)

    # Mild random zoom-in (90% to 100% crop, resized back to 384x384)
    crop_frac = tf.random.uniform(shape=[], minval=0.90, maxval=1.0, dtype=tf.float32)
    crop_size = tf.cast(tf.round(crop_frac * IMAGE_SIZE), tf.int32)
    image = tf.image.random_crop(image, size=[crop_size, crop_size, 3])
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE], method="bilinear")

    # Mild brightness and contrast jitter
    image = tf.image.random_brightness(image, max_delta=12.0)
    image = tf.image.random_contrast(image, lower=0.90, upper=1.10)
    return tf.clip_by_value(image, 0.0, 255.0)


def make_dataset(images_uint8, labels, training=False):
    """Build a fast tf.data pipeline from cached uint8 images."""
    dataset = tf.data.Dataset.from_tensor_slices((images_uint8, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(labels),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def _prepare(image_u8, label):
        image = tf.cast(image_u8, tf.float32)
        if training:
            image = augment_fundus(image)
        image = preprocess_input(image)
        label_one_hot = tf.one_hot(label, depth=NUM_CLASSES, dtype=tf.float32)
        return image, label_one_hot

    dataset = dataset.map(_prepare, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_improved_resnet50(dropout_rate=0.4):
    """Build ResNet50 classifier with float32 softmax head for mixed precision."""
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)

    return models.Model(inputs, outputs, name="improved_resnet50"), base_model


class MacroF1CheckpointCallback(tf.keras.callbacks.Callback):
    """Track validation Accuracy, Macro F1, and QWK; save best composite model."""

    def __init__(self, val_dataset, val_labels, save_path):
        super().__init__()
        self.val_dataset = val_dataset
        self.val_labels = val_labels
        self.save_path = Path(save_path)
        self.best_score = -1.0
        self.best_metrics = {}

    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(self.val_dataset, verbose=0)
        preds = np.argmax(probs, axis=1)

        acc = accuracy_score(self.val_labels, preds)
        macro_f1 = f1_score(self.val_labels, preds, average="macro", zero_division=0)
        qwk = cohen_kappa_score(self.val_labels, preds, weights="quadratic")
        composite = 0.5 * acc + 0.5 * macro_f1

        if logs is not None:
            logs["val_macro_f1"] = macro_f1
            logs["val_qwk"] = qwk
            logs["val_composite"] = composite

        marker = ""
        if composite > self.best_score:
            self.best_score = composite
            self.best_metrics = {
                "epoch": epoch + 1,
                "val_acc": float(acc),
                "val_macro_f1": float(macro_f1),
                "val_qwk": float(qwk),
                "val_composite": float(composite),
            }
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.save_path)
            marker = "  [SAVED BEST]"

        print(
            f" — val_acc: {acc:.4f} | val_macro_f1: {macro_f1:.4f} | "
            f"val_qwk: {qwk:.4f} | composite: {composite:.4f}{marker}"
        )


def train_improved_resnet50():
    """Run two-stage ResNet50 training and save best validation checkpoint."""
    configure_runtime()

    dataframe = load_metadata()
    train_df, val_df, _ = split_dataset(dataframe, random_state=SEED)

    train_images, train_labels = preload_split_uint8(train_df, "train")
    val_images, val_labels = preload_split_uint8(val_df, "validation")

    train_ds = make_dataset(train_images, train_labels, training=True)
    val_ds = make_dataset(val_images, val_labels, training=False)

    class_weights = compute_soft_class_weights(train_labels, power=0.5)
    print("Softened class weights:", {k: round(v, 3) for k, v in class_weights.items()})

    model, base_model = build_improved_resnet50(dropout_rate=0.4)
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    # ---------------- STAGE 1: HEAD WARMUP ----------------
    print("\n=== Stage 1: Training classification head (frozen backbone) ===")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    checkpoint_cb = MacroF1CheckpointCallback(val_ds, val_labels, MODEL_PATH)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint_cb,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
                verbose=1,
            ),
        ],
    )

    # ---------------- STAGE 2: FINE-TUNE CONV4 + CONV5 ----------------
    print("\n=== Stage 2: Fine-tuning conv4 + conv5 (BatchNorm frozen) ===")
    base_model.trainable = True
    for layer in base_model.layers:
        is_target_block = layer.name.startswith("conv4_") or layer.name.startswith("conv5_")
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = is_target_block and not is_bn

    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Trainable backbone layers: {trainable_count}")

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint_cb,
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_composite",
                mode="max",
                patience=8,
                restore_best_weights=True,
                verbose=1,
            ),
        ],
    )

    print(f"\nTraining complete. Best validation metrics: {checkpoint_cb.best_metrics}")
    print(f"Best candidate model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_improved_resnet50()
