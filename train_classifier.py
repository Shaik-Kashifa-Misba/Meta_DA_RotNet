import warnings
import numpy as np


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms

from dataset import ImageDomainDataset
from classifier import CIFARClassifier


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -----------------------------
# TRANSFORMS (FIXED)
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])


# -----------------------------
# DATASETS
# -----------------------------
train_dataset = ImageDomainDataset(
    root="./data",
    train=True,
    transform=transform
)

test_dataset = ImageDomainDataset(
    root="./data",
    train=False,
    transform=transform
)


# -----------------------------
# DATALOADERS
# -----------------------------
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)


# Split test dataset
adapt_size = 2000
eval_size = len(test_dataset) - adapt_size

adapt_dataset, eval_dataset = random_split(test_dataset, [adapt_size, eval_size])

adapt_loader = DataLoader(adapt_dataset, batch_size=128, shuffle=True)
eval_loader = DataLoader(eval_dataset, batch_size=128, shuffle=False)


# -----------------------------
# MODEL (IMPORTANT FIX)
# -----------------------------
model = CIFARClassifier("rotnet_backbone.pth").to(device)
print("Using RotNet Pretrained Backbone")


# -----------------------------
# LOSS & OPTIMIZER
# -----------------------------
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# -----------------------------
# TRAINING PHASE
# -----------------------------
num_epochs = 30

print("\nStarting Training...")

for epoch in range(num_epochs):

    model.train()
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_function(outputs, labels)

        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)

        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    train_accuracy = 100 * correct_predictions / total_samples

    print(f"Epoch [{epoch+1}/{num_epochs}] Train Accuracy: {train_accuracy:.2f}%")


print("\nInitial Training Complete")


# -----------------------------
# PARTIAL BACKBONE ADAPTATION
# -----------------------------
for name, param in model.features.named_parameters():
    param.requires_grad = False   # freeze backbone

print("\nBackbone frozen. Adapting classifier...")


adapt_optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)


# -----------------------------
# ADAPTATION PHASE
# -----------------------------
adapt_epochs = 10

for epoch in range(adapt_epochs):

    model.train()
    adapt_correct = 0
    adapt_total = 0

    for images, labels in adapt_loader:

        images = images.to(device)
        labels = labels.to(device)

        adapt_optimizer.zero_grad()

        outputs = model(images)
        loss = loss_function(outputs, labels)

        loss.backward()
        adapt_optimizer.step()

        _, predicted = torch.max(outputs, 1)

        adapt_total += labels.size(0)
        adapt_correct += (predicted == labels).sum().item()

    adapt_accuracy = 100 * adapt_correct / adapt_total

    print(f"Adapt Epoch [{epoch+1}/{adapt_epochs}] Accuracy: {adapt_accuracy:.2f}%")


# -----------------------------
# FINAL EVALUATION
# -----------------------------
model.eval()

eval_correct = 0
eval_total = 0

with torch.no_grad():

    for images, labels in eval_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        eval_total += labels.size(0)
        eval_correct += (predicted == labels).sum().item()


final_accuracy = 100 * eval_correct / eval_total

print(f"\nFinal Evaluation Accuracy: {final_accuracy:.2f}%")
print("Training Complete")


# -----------------------------
# SAVE FINAL MODEL
# -----------------------------
torch.save(model.state_dict(), "final_model.pth")
print("Final model saved as final_model.pth")