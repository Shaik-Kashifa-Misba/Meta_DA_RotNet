import random
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

from domains import get_domain_transforms


class MetaTaskGenerator:

    def __init__(self, data_root="./data"):
        self.data_root = data_root
        self.domains = get_domain_transforms()

        # ✅ Add normalization
        self.normalize = transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))

    def sample_task(self, support_size=64, query_size=64):

        domain_name = random.choice(list(self.domains.keys()))
        domain_transform = self.domains[domain_name]

        # ✅ Combine transform + normalize
        transform = transforms.Compose([
        domain_transform,

        # ✅ ensure PIL image
        transforms.Lambda(lambda x: x if hasattr(x, "rotate") else transforms.ToPILImage()(x)),

        transforms.Resize((32,32)),
        transforms.ToTensor(),
        self.normalize
        ])
        

        dataset = CIFAR10(
            root=self.data_root,
            train=True,
            download=True,
            transform=transform
        )

        # ✅ FIX: sample SAME CLASS (important!)
        class_id = random.randint(0, 9)

        class_indices = [i for i, label in enumerate(dataset.targets) if label == class_id]
        random.shuffle(class_indices)

        support_indices = class_indices[:support_size]
        query_indices = class_indices[support_size:support_size + query_size]

        support_set = Subset(dataset, support_indices)
        query_set = Subset(dataset, query_indices)

        support_loader = DataLoader(support_set, batch_size=support_size)
        query_loader = DataLoader(query_set, batch_size=query_size)

        return support_loader, query_loader, domain_name