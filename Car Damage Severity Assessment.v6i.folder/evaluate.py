import torch
import numpy as np

from model import CarDamageModel
from data_loader import test_loader, train_data
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = CarDamageModel().to(device)
model.load_state_dict(
    torch.load("best_model.pth", map_location=device, weights_only=True)
)

# torch.save(model.state_dict(), "best_model_v2.pth")

print("Backup model saved successfully!")

model.eval()

actual_labels = []
predicted_labels = []

actual_severity = []
predicted_severity = []

severity_values = [20, 55, 85]

# Testing
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        class_output, severity_output = model(images)

        predictions = torch.argmax(class_output, dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())

        actual_severity.extend(
            [severity_values[i] for i in labels.numpy()]
        )

        predicted_severity.extend(
            (severity_output.cpu().numpy().flatten() * 100)
        )

# Classification results
print("\nCLASSIFICATION RESULTS")

print("Accuracy:", accuracy_score(actual_labels, predicted_labels) * 100)

print(classification_report(
    actual_labels,
    predicted_labels,
    target_names=train_data.classes,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(actual_labels, predicted_labels))


# Regression results
print("\nREGRESSION RESULTS")

print("MAE:", mean_absolute_error(actual_severity, predicted_severity))

print("MSE:", mean_squared_error(actual_severity, predicted_severity))

print("RMSE:", np.sqrt(
    mean_squared_error(actual_severity, predicted_severity)
))

print("R2 Score:", r2_score(actual_severity, predicted_severity))