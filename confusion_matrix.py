import warnings
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning)

import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from dataset import ImageDomainDataset
from classifier import CIFARClassifier


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset transformation
transform = transforms.ToTensor()


# Load test dataset using wrapper class
test_dataset = ImageDomainDataset(
    root="./data",
    train=False,
    transform=transform
)


test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)


# Load trained model
model = CIFARClassifier().to(device)
model.load_state_dict(torch.load("meta_model.pth"))
model.eval()


# Store predictions
all_predictions = []
all_true_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_true_labels.extend(labels.numpy())


# Compute confusion matrix
cm = confusion_matrix(all_true_labels, all_predictions)


# Plot confusion matrix
plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.show()