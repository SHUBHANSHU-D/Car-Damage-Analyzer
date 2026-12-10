import torch
import torch.nn as nn
from torchvision import models


class CarDamageModel(nn.Module):

    def __init__(self):

        super(CarDamageModel, self).__init__()

        # Load pretrained MobileNetV2
        self.backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        # Get number of input features
        in_features = self.backbone.last_channel

        # Remove original classifier
        self.backbone.classifier = nn.Identity()

        # Classification head
        self.classifier_head = nn.Linear(in_features, 3)

        # Regression head
        self.regression_head = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        features = self.backbone(x)

        class_output = self.classifier_head(features)

        severity_output = self.regression_head(features)

        return class_output, severity_output

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CarDamageModel().to(device)

    sample = torch.randn(2, 3, 224, 224).to(device)

    class_output, severity_output = model(sample)

    print("Classification output:", class_output.shape)
    print("Regression output:", severity_output.shape)

    print("Model device:", device)
    print("Model working successfully!")