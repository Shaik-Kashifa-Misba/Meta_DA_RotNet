import streamlit as st

st.set_page_config(layout="wide")

st.title("📘 Project Overview")

st.markdown("---")

# Problem
st.subheader("📌 Problem Statement")
st.write("Models trained on one domain fail under domain shifts such as blur, noise, or grayscale.")

st.markdown("---")

# Solution
st.subheader("💡 Solution Approach")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
- RotNet for self-supervised feature learning  
- CIFAR-10 classifier  
- Domain transformations applied  
""")

with col2:
    st.markdown("""
- Meta-learning for fast adaptation  
- Improved robustness  
- Better generalization  
""")

st.markdown("---")

# Pipeline
st.subheader("⚙️ Pipeline")

st.markdown("""
1. RotNet Training  
2. Feature Extraction  
3. Classifier Training  
4. Domain Adaptation  
5. Meta Learning  
""")

st.markdown("---")

# Results
st.subheader("📊 Results")

st.success("✔ Strong performance on CIFAR-like images (~72% accuracy)")
st.warning("⚠ Confidence drops under domain shift (expected behavior)")