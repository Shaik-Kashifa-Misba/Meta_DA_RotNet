import torch
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10


# -----------------------------
# CLASSIFICATION DATASET
# -----------------------------
class ImageDomainDataset(CIFAR10):

    def __init__(self, root="./data", train=True, transform=None):
        super().__init__(
            root=root,
            train=train,
            download=True,
            transform=transform
        )

    def get_class_names(self):
        return self.classes


# -----------------------------
# ROTNET DATASET (FINAL FIXED)
# -----------------------------
class RotNetDataset(CIFAR10):

    def __init__(self, root="./data", train=True):
        super().__init__(
            root=root,
            train=train,
            download=True,
            transform=None  # 🔥 ALWAYS None (VERY IMPORTANT)
        )

        # Only ONE transform pipeline
        self.to_tensor = transforms.ToTensor()

    def __getitem__(self, index):
        image, _ = super().__getitem__(index)

        # ---- Ensure PIL Image ----
        if not hasattr(image, "rotate"):
            image = transforms.ToPILImage()(image)

        # ---- Random rotation ----
        rotation_label = torch.randint(0, 4, (1,)).item()

        image = transforms.functional.rotate(image, rotation_label * 90)

        # ---- Convert to tensor (ONLY ONCE) ----
        image = self.to_tensor(image)

        return image, rotation_label