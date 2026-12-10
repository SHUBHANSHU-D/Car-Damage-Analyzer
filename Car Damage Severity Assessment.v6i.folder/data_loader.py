import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Dataset paths
base_path = "Car Damage Severity Assessment.v6i.folder"

train_path = f"{base_path}/dataset/train"
valid_path = f"{base_path}/valid"
test_path = f"{base_path}/test"

# Image transformations
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load datasets
train_data = datasets.ImageFolder(train_path, transform=train_transform)
valid_data = datasets.ImageFolder(valid_path, transform=test_transform)
test_data = datasets.ImageFolder(test_path, transform=test_transform)

# Data loaders
train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=8, shuffle=False)
test_loader = DataLoader(test_data, batch_size=8, shuffle=False)

# Check dataset
print("Classes:", train_data.classes)
print("Training images:", len(train_data))
print("Validation images:", len(valid_data))
print("Testing images:", len(test_data))

print("Dataset loaded successfully!")