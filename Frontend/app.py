import streamlit as st

st.set_page_config(page_title="Meta Learning Project", layout="wide")

# 🌙 Global Styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    h1, h2, h3 {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# 🌈 Gradient Header
st.markdown("""
<div style='
    background: linear-gradient(90deg, #4b6cb7, #182848);
    padding: 25px;
    border-radius: 12px;
    text-align: center;
'>
    <h1 style='color:white;'>Meta Learning for Robust Domain Adaptation</h1>
    <p style='color:white;'>RotNet + CIFAR-10 + Domain Adaptation</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 🔷 Feature Cards
col1, col2, col3 = st.columns(3)

with col1:
    st.info("🔍 **RotNet**\n\nSelf-supervised feature learning using rotation prediction.")

with col2:
    st.success("🌍 **Domain Adaptation**\n\nHandles blur, grayscale, noise shifts.")

with col3:
    st.warning("⚡ **Meta Learning**\n\nLearns to adapt quickly to new domains.")

st.markdown("---")

# 📌 Description
st.markdown("""
### 🚀 What This App Demonstrates

- Robust feature extraction using RotNet  
- CIFAR-10 image classification  
- Effect of domain shifts on predictions  
- Confidence variation under transformations  

👉 Use the sidebar to explore:
- Model Inference  
- Domain Adaptation  
- Project Overview  
""")