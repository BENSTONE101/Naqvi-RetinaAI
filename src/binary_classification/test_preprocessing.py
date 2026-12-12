from src.binary_classification.dataset_loader import load_binary_metadata
from src.binary_classification.preprocessing import preprocess_image

# Load dataset metadata
df = load_binary_metadata()

# Select the first image
sample = df.iloc[0]

# Preprocess the image
image = preprocess_image(sample["image_path"])

print("Preprocessing test successful!")
print("Image path:", sample["image_path"])
print("Binary label:", sample["binary_label"])
print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum pixel value:", image.min())
print("Maximum pixel value:", image.max())