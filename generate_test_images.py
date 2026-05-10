import torchvision
import os

# create folder
os.makedirs("demo_images", exist_ok=True)

# load CIFAR dataset
dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True
)

classes = dataset.classes

saved = set()

# save 1 image per class
for img, label in dataset:
    name = classes[label]

    if name not in saved:
        img.save(f"demo_images/{name}.png")
        saved.add(name)

    if len(saved) == 10:
        break

print("Images saved in demo_images folder!")