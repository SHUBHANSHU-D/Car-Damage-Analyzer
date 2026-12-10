import torch
import torch.nn as nn
import torch.optim as optim

from model import CarDamageModel
from data_loader import train_loader, valid_loader


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Training on:", device)


# Initialize model
model = CarDamageModel().to(device)


# Loss functions


class_weights = torch.tensor(
    [1.0, 1.3, 1.0],
    dtype=torch.float32
).to(device)

classification_loss = nn.CrossEntropyLoss(
    weight=class_weights
)
regression_loss = nn.MSELoss()


# Optimizer
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.0001
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# Regression targets
severity_values = [0.20, 0.55, 0.85]


# Training settings
epochs = 15
best_accuracy = 0.0


for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Convert class labels into severity scores
        severity_targets = torch.tensor(
            [severity_values[i] for i in labels.cpu().tolist()],
            dtype=torch.float32
        ).to(device).unsqueeze(1)

        # Forward pass
        class_output, severity_output = model(images)

        # Calculate losses
        loss1 = classification_loss(class_output, labels)
        loss2 = regression_loss(severity_output, severity_targets)

        loss = loss1 + (5 * loss2)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            labels = labels.to(device)

            class_output, severity_output = model(images)

            predictions = torch.argmax(class_output, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    avg_loss = total_loss / len(train_loader)
    scheduler.step(accuracy)

    print(f"\nEpoch [{epoch+1}/{epochs}]")
    print(f"Training Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")

    # Save best model
    if accuracy > best_accuracy:

        best_accuracy = accuracy

        torch.save(model.state_dict(), "best_model.pth")

        print("Best model saved!")

print("\nTraining completed!")
print("Best Validation Accuracy:", best_accuracy)
