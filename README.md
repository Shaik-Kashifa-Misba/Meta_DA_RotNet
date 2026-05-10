# Meta Learning for Robust Domain Adaptation using RotNet

## Live Demo

[Open Streamlit Application](https://metadarotnet-gko68x5vdkujk6sdfgjdva.streamlit.app/)

---

## GitHub Repository

[View Source Code](https://github.com/Shaik-Kashifa-Misba/Meta_DA_RotNet)

---

# Project Overview

This project focuses on solving the problem of domain shift in deep learning models using Meta-Learning and Self-Supervised Learning techniques. The system combines RotNet-based feature learning with domain adaptation strategies to improve image classification robustness under varying image conditions.

The project is implemented using PyTorch and Streamlit and trained using the CIFAR-10 dataset.

---

# Problem Statement

Deep learning models usually perform well only on data distributions similar to their training data. When tested on new or modified images, their performance drops significantly due to domain shift.

This project aims to improve model adaptability and robustness under different image conditions such as:
- Blur
- Grayscale
- Noise
- Rotation
- Brightness variations

---

# Objectives

- Implement self-supervised learning using RotNet
- Improve feature extraction without labeled data
- Simulate domain shifts using image transformations
- Apply meta-learning for fast adaptation
- Build an interactive frontend interface
- Evaluate robustness under multiple domains

---

# Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Streamlit
- PIL

---

# Dataset

The project uses the CIFAR-10 dataset containing 10 image classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

Image Size: 32 × 32 pixels

---

# Project Workflow

1. RotNet Self-Supervised Training
2. Feature Extraction using CNN Backbone
3. CIFAR-10 Classifier Training
4. Domain Transformation Generation
5. Meta-Learning Adaptation
6. Model Inference and Visualization

---

# Features

- RotNet self-supervised learning
- CNN-based feature extraction
- Domain adaptation analysis
- Meta-learning training
- CIFAR-10 image classification
- Interactive Streamlit frontend
- Prediction confidence visualization

---

# Screenshots

## RotNet Training Output

![RotNet Training](screenshots/rotnet_training_output.jpeg)

---

## Classifier Training Output

![Classifier Training](screenshots/classifier_training_output.jpeg)

---

## Model Inference Terminal Output

![Model Inference Terminal](screenshots/model_inference_terminal.jpeg)

---

## Domain Adaptation Interface

![Domain Adaptation UI](screenshots/domain_adaptation_ui.jpeg)

---

## Model Inference Interface

![Model Inference UI](screenshots/model_inference_ui.jpeg)

---

# Running the Project

## Step 1: Clone Repository

```bash
git clone https://github.com/Shaik-Kashifa-Misba/Meta_DA_RotNet.git
```

## Step 2: Navigate to Project Folder

```bash
cd Meta_DA_RotNet
```

## Step 3: Create Virtual Environment

```bash
python -m venv venv
```

## Step 4: Activate Virtual Environment

### Windows

```bash
.\venv\Scripts\activate
```

---

## Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 6: Train RotNet

```bash
python train.py
```

---

## Step 7: Train Classifier

```bash
python train_classifier.py
```

---

## Step 8: Meta-Learning Training

```bash
python meta_train.py
```

---

## Step 9: Test Model

```bash
python test_model.py
```

---

## Step 10: Run Frontend

```bash
streamlit run Frontend/app.py
```

---

# Evaluation Metrics

- Accuracy
- Confidence Score
- Training Loss
- Domain Adaptation Performance

---

# Real-Time Applications

- Autonomous Driving
- Medical Image Analysis
- Surveillance Systems
- Robotics and Automation
- Industrial Defect Detection
- Adaptive AI Systems

---

# Future Scope

- Integration with larger real-world datasets
- Real-time webcam inference
- Cloud deployment optimization
- Advanced architectures like ResNet and Vision Transformers
- Improved domain generalization techniques

---

# Conclusion

This project demonstrates how Meta-Learning and Self-Supervised Learning can improve robustness against domain shifts in image classification tasks. RotNet helps learn meaningful feature representations, while meta-learning improves adaptability across varying domains.

The system successfully performs classification and domain adaptation analysis using multiple transformed image conditions.

---

# Author

## Kashifa Misba Shaik

B.Tech – Computer Science Engineering(Data Science)

Machine Learning | Deep Learning | Domain Adaptation | Data Science
