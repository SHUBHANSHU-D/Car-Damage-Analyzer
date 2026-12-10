from PIL import Image

from predict import load_model, predict_image

# Load model
model = load_model()

# Load test image
from pathlib import Path

image_path = (
    Path(__file__).resolve().parent
    / "Car Damage Severity Assessment.v6i.folder"
    / "test_image_1.jpg"
)

image = Image.open(image_path)
# Predict
result = predict_image(image, model)

print("\nCAR DAMAGE ANALYSIS")
print("-------------------")

print("Damage:", result["damage"])
print("Confidence:", round(result["confidence"], 2), "%")
print("Severity Index:", round(result["severity"], 2))