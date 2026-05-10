import warnings
import numpy as np



print("Meta training script started")

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

from classifier import CIFARClassifier
from meta_tasks import MetaTaskGenerator


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -----------------------------
# MODEL (IMPORTANT FIX)
# -----------------------------
model = CIFARClassifier("rotnet_backbone.pth").to(device)


# -----------------------------
# LOSS & OPTIMIZER
# -----------------------------
loss_function = nn.CrossEntropyLoss()
meta_optimizer = optim.Adam(model.parameters(), lr=0.001)


# -----------------------------
# TASK GENERATOR
# -----------------------------
task_generator = MetaTaskGenerator()


# -----------------------------
# META TRAIN SETTINGS
# -----------------------------
meta_epochs = 30
tasks_per_epoch = 20

print("Starting Meta Training...\n")


# -----------------------------
# META TRAIN LOOP (FIXED)
# -----------------------------
for epoch in range(meta_epochs):

    total_meta_loss = 0

    for task_id in range(tasks_per_epoch):

        support_loader, query_loader, domain_name = task_generator.sample_task()

        print(f"Epoch {epoch+1} | Task {task_id+1} | Domain: {domain_name}")


        # -----------------------------
        # FAST MODEL (CLONE)
        # -----------------------------
        fast_model = CIFARClassifier("rotnet_backbone.pth").to(device)
        fast_model.load_state_dict(model.state_dict())

        inner_optimizer = optim.SGD(fast_model.parameters(), lr=0.01)


        # -----------------------------
        # INNER LOOP (SUPPORT SET)
        # -----------------------------
        fast_model.train()

        for images, labels in support_loader:

            images = images.to(device)
            labels = labels.to(device)

            inner_optimizer.zero_grad()

            predictions = fast_model(images)
            loss = loss_function(predictions, labels)

            loss.backward()
            inner_optimizer.step()


        # -----------------------------
        # OUTER LOOP (QUERY SET) - FIXED
        # -----------------------------
        fast_model.eval()

        meta_optimizer.zero_grad()

        for images, labels in query_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = fast_model(images)
            loss = loss_function(outputs, labels)

            loss.backward()
            total_meta_loss += loss.item()

        meta_optimizer.step()


    avg_loss = total_meta_loss / tasks_per_epoch

    print(f"\nEpoch [{epoch+1}/{meta_epochs}] Meta Loss: {avg_loss:.4f}\n")


print("Meta-training complete")


# -----------------------------
# SAVE MODEL
# -----------------------------
torch.save(model.state_dict(), "meta_model.pth")
print("Meta model saved successfully!")