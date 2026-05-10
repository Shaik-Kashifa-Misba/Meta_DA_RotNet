import streamlit as st
import torch
import torch.nn.functional as F
from classifier import CIFARClassifier
import torchvision.transforms as transforms
from PIL import Image, ImageFilter

st.set_page_config(layout="wide")

st.title("🌍 Domain Adaptation Analysis")

classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

@st.cache_resource
def load_model():
    model = CIFARClassifier("../rotnet_backbone.pth")
    model.load_state_dict(torch.load("../final_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def predict(img):
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        probs = F.softmax(out, dim=1)
        conf, pred = torch.max(probs, 1)
    return classes[pred.item()], conf.item()*100

uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    blurred = image.filter(ImageFilter.BLUR)
    gray = image.convert("L").convert("RGB")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(image, caption="Original")
        p, c = predict(image)
        st.success(f"{p} ({c:.2f}%)")

    with col2:
        st.image(blurred, caption="Blurred")
        p, c = predict(blurred)
        st.warning(f"{p} ({c:.2f}%)")

    with col3:
        st.image(gray, caption="Grayscale")
        p, c = predict(gray)
        st.error(f"{p} ({c:.2f}%)")