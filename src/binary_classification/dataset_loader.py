import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = os.path.expanduser(
    "~/.cache/kagglehub/competitions/aptos2019-blindness-detection"
)

IMAGE_DIR = os.path.join(DATASET_PATH, "train_images")
CSV_PATH = os.path.join(DATASET_PATH, "train.csv")


def load_binary_metadata():
    df = pd.read_csv(CSV_PATH)

    # Convert five original grades into two classes:
    # 0 = No DR, 1–4 = DR
    df["binary_label"] = (df["diagnosis"] > 0).astype(int)

    df["image_path"] = df["id_code"].apply(
        lambda image_id: os.path.join(IMAGE_DIR, f"{image_id}.png")
    )

    # Verify that all image files exist
    missing = df[~df["image_path"].apply(os.path.isfile)]

    if not missing.empty:
        raise FileNotFoundError(
            f"{len(missing)} image files are missing."
        )

    return df[["image_path", "binary_label"]]


def split_binary_dataset(df):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["binary_label"],
        random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["binary_label"],
        random_state=42
    )

    return train_df, val_df, test_df


if __name__ == "__main__":
    df = load_binary_metadata()
    train_df, val_df, test_df = split_binary_dataset(df)

    print("Binary classification dataset loaded successfully!")
    print("\nClass distribution:")
    print(df["binary_label"].value_counts().sort_index())

    print("\nDataset splits:")
    print(f"Training:   {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Testing:    {len(test_df)}")