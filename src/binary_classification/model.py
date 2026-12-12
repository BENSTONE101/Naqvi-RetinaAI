from tensorflow import keras
from tensorflow.keras import layers


def build_binary_model():
    model = keras.Sequential([
        keras.Input(shape=(64, 64, 3)),

        layers.Flatten(),

        # Dense Layer 1
        layers.Dense(128, activation="relu"),

        # Dense Layer 2
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")
        ]
    )

    return model


if __name__ == "__main__":
    model = build_binary_model()

    model.summary()