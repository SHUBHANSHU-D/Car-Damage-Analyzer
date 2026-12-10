import torch
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image
from pathlib import Path

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "Car Damage Severity Assessment.v6i.folder"

sys.path.insert(0, str(MODEL_DIR))

from model import CarDamageModel

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model path
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "best_model_final.pth"
# Classes
classes = ["Minor", "Moderate", "Severe"]
def estimate_repair_cost(damage):
    cost_ranges = {
        "Minor": "₹2,000 - ₹8,000",
        "Moderate": "₹8,000 - ₹25,000",
        "Severe": "₹25,000 - ₹60,000+"
    }

    return cost_ranges.get(damage, "Unable to estimate")

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# Load model
def load_model():

    model = CarDamageModel().to(device)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )

    model.eval()

    return model


# Prediction function
def predict_image(image, model):

    image = image.convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        class_output, severity_output = model(image_tensor)

        probabilities = F.softmax(class_output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

        severity = severity_output.item() * 100
        damage = classes[prediction.item()]
        repair_cost = estimate_repair_cost(damage)

    return {
        "damage": classes[prediction.item()],
        "confidence": confidence.item() * 100,
        "severity": severity,
        "repair_cost": repair_cost
    }