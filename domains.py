import torch
import torchvision.transforms as transforms


def get_domain_transforms():

    domains = {

    "rgb": transforms.Compose([
        transforms.ToTensor()
    ]),

    "grayscale": transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ]),

    "blur": transforms.Compose([
        transforms.GaussianBlur(kernel_size=3),
        transforms.ToTensor()
    ]),

    "noise": transforms.Compose([
        transforms.ToTensor()
    ]),

    "brightness": transforms.Compose([
        transforms.ColorJitter(brightness=0.5),
        transforms.ToTensor()
    ]),

    "contrast": transforms.Compose([
        transforms.ColorJitter(contrast=0.5),
        transforms.ToTensor()
    ]),

    "color_jitter": transforms.Compose([
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
        transforms.ToTensor()
    ]),

    "rotation": transforms.Compose([
        transforms.RandomRotation(25),
        transforms.ToTensor()
    ])
    }

    return domains