import torch
import torch.nn.functional as F
from classifier import CIFARClassifier
import torchvision.transforms as transforms
from PIL import Image

classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

# ✅ Load correct model
model = CIFARClassifier("rotnet_backbone.pth")
model.load_state_dict(torch.load("final_model.pth", map_location="cpu"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

# Test image
image = Image.open("demo_images/dog.png").convert("RGB")

x = transform(image).unsqueeze(0)

with torch.no_grad():
    out = model(x)
    probs = F.softmax(out, dim=1)

    confidence, pred = torch.max(probs, 1)

print("\n===== MODEL OUTPUT =====")
print(f"Predicted Class: {classes[pred.item()]}")
print(f"Confidence: {confidence.item()*100:.2f}%\n")

print("All Class Probabilities:")
for i, p in enumerate(probs[0]):
    print(f"{classes[i]}: {p.item()*100:.2f}%")