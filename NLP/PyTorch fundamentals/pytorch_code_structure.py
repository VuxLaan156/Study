# ====================================
# 1. IMPORT LIBRARIES
# ====================================

import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


# ====================================
# 2. CONFIGURATION
# ====================================

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10

device = "cuda" if torch.cuda.is_available() else "cpu"


# ====================================
# 3. LOAD & PREPROCESS DATA
# ====================================

# Define transforms
# Load dataset
# Inspect data


# ====================================
# 4. SPLIT DATASET
# ====================================

# Training set
# Validation set
# Test set


# ====================================
# 5. CREATE DATALOADERS
# ====================================

# train_loader
# val_loader
# test_loader


# ====================================
# 6. DEFINE MODEL ARCHITECTURE
# ====================================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Define layers

    def forward(self, x):
        # Forward propagation
        return x


# ====================================
# 7. INITIALIZE MODEL
# ====================================

# model = CNN().to(device)
# loss_fn = ...
# optimizer = ...


# ====================================
# 8. TRAINING FUNCTION
# ====================================

def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()

    # Training loop
    # Forward pass
    # Calculate loss
    # Backward pass
    # Update parameters


# ====================================
# 9. EVALUATION FUNCTION
# ====================================

def evaluate(model, loader, loss_fn):
    model.eval()

    # Disable gradients
    # Calculate loss
    # Calculate accuracy


# ====================================
# 10. MAIN TRAINING LOOP
# ====================================

# for epoch in range(EPOCHS):
#     train_one_epoch(...)
#     evaluate(...)


# ====================================
# 11. FINAL TESTING
# ====================================

# Evaluate model on test set


# ====================================
# 12. SAVE MODEL
# ====================================

# torch.save(model.state_dict(), ...)