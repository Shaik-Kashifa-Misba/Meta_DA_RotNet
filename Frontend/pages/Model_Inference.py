import streamlit as st
import torch
import torch.nn.functional as F
from classifier import CIFARClassifier
import torchvision.transforms as transforms
from PIL import Image

st.set_page_config(layout="wide")

st.title("🔍 Model Inference")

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

uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Input Image", use_container_width=True)

    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
        probs = F.softmax(out, dim=1)
        conf, pred = torch.max(probs, 1)

    with col2:
        st.markdown("## 🎯 Prediction")
        st.metric("Predicted Class", classes[pred.item()])
        st.metric("Confidence", f"{conf.item()*100:.2f}%")

        st.markdown("---")
        st.markdown("### 📊 Class Probabilities")

        for i, p in enumerate(probs[0]):
            st.progress(float(p))
            st.write(f"{classes[i]} — {p.item()*100:.2f}%")