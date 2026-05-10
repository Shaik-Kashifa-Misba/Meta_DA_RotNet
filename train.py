import warnings
import numpy as np



import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset import RotNetDataset
from model import RotNet


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# Load dataset
train_dataset = RotNetDataset(train=True)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=0
)


# Initialize model
model = RotNet().to(device)


# Loss and optimizer
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Training configuration
num_epochs = 10


# Training loop
for epoch in range(num_epochs):

    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        predictions = model(images)
        loss = loss_function(predictions, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(predictions, 1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()


    epoch_loss = total_loss / len(train_loader)
    epoch_accuracy = 100 * correct_predictions / total_samples

    print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.2f}%")


print("RotNet self-supervised training completed.")


# Save backbone features
torch.save(model.features.state_dict(), "rotnet_backbone.pth")
print("Feature backbone saved as rotnet_backbone.pth")



model.eval()

with torch.no_grad():

    sample_image, sample_label = train_dataset[0]

    sample_image = sample_image.unsqueeze(0).to(device)

    output = model(sample_image)
    _, predicted_rotation = torch.max(output, 1)

    predicted_rotation = predicted_rotation.item()


display_image = sample_image.squeeze().cpu().permute(1, 2, 0)

plt.imshow(display_image)
plt.title(f"Predicted Rotation: {predicted_rotation * 90}°")
plt.axis("off")
plt.show()