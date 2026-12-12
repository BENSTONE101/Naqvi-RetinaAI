"""
Dataset loading and stratified splitting utilities for APTOS 2019.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split


DATASET_PATH = os.path.expanduser(
    "~/.cache/kagglehub/competitions/aptos2019-blindness-detection"
)

IMAGE_DIRECTORY = os.path.join(DATASET_PATH, "train_images")
CSV_PATH = os.path.join(DATASET_PATH, "train.csv")


def load_metadata():
    """Load image paths and their diabetic retinopathy labels."""

    dataframe = pd.read_csv(CSV_PATH)

    dataframe["image_path"] = dataframe["id_code"].apply(
        lambda image_id: os.path.join(
            IMAGE_DIRECTORY, f"{image_id}.png"
        )
    )

    if not dataframe["image_path"].apply(os.path.isfile).all():
        raise FileNotFoundError("One or more retinal images are missing.")

    return dataframe


def split_dataset(dataframe, random_state=42):
    """Create stratified 70/15/15 training, validation and test splits."""

    train_df, temporary_df = train_test_split(
        dataframe,
        test_size=0.30,
        stratify=dataframe["diagnosis"],
        random_state=random_state
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        stratify=temporary_df["diagnosis"],
        random_state=random_state
    )

    return train_df, validation_df, test_df
