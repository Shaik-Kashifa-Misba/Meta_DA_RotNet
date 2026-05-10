import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import torch
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

from classifier import CIFARClassifier

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

dataset = CIFAR10(root='./data', train=False, download=True, transform=transform)

model = CIFARClassifier().to(device)
model.load_state_dict(torch.load("meta_model.pth"))
model.eval()

features = []
labels = []

with torch.no_grad():
    for i in range(1000):  
        img, label = dataset[i]
        img = img.unsqueeze(0)

        feat = model.features(img).view(-1)
        features.append(feat.numpy())
        labels.append(label)

features = np.array(features)
from sklearn.preprocessing import StandardScaler
features = StandardScaler().fit_transform(features)

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    max_iter=1000,
    random_state=42
)
reduced = tsne.fit_transform(features)

plt.figure(figsize=(10,8))

scatter = plt.scatter(
    reduced[:,0],
    reduced[:,1],
    c=labels,
    cmap="tab10",
    s=15
)

plt.colorbar(scatter)
plt.title("t-SNE Feature Visualization of CIFAR Classes")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")

plt.show()