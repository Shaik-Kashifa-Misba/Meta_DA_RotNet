import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import torch
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

from classifier import CIFARClassifier

device = torch.device("cpu")


rgb_transform = transforms.ToTensor()


gray_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])


rgb_dataset = CIFAR10(root='./data', train=False, download=True, transform=rgb_transform)
gray_dataset = CIFAR10(root='./data', train=False, download=True, transform=gray_transform)


model = CIFARClassifier().to(device)
model.load_state_dict(torch.load("meta_model.pth", map_location=device))
model.eval()

features = []
domains = []

with torch.no_grad():

  
    for i in range(500):
        img, _ = rgb_dataset[i]
        img = img.unsqueeze(0)

        feat = model.features(img).view(-1)
        features.append(feat.numpy())
        domains.append(0)   # RGB

   
    for i in range(500):
        img, _ = gray_dataset[i]
        img = img.unsqueeze(0)

        feat = model.features(img).view(-1)
        features.append(feat.numpy())
        domains.append(1)  


features = np.array(features)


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

rgb_points = reduced[np.array(domains) == 0]
gray_points = reduced[np.array(domains) == 1]

plt.scatter(rgb_points[:,0], rgb_points[:,1], label="RGB Domain", alpha=0.7)
plt.scatter(gray_points[:,0], gray_points[:,1], label="Grayscale Domain", alpha=0.7)

plt.legend()
plt.title("Feature Distribution Across Domains")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")

plt.show()