import torch
import torch.nn as nn
from datapreprocessing import vocab, train_loader, test_loader
import os
from pathlib import Path
from LSTMmodel import LSTM

if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator().type
else:
    device = 'cpu'

model = LSTM(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128,
    pad_idx=vocab["<PAD>"]
).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0005
)
X_batch, y_batch = next(iter(train_loader))
X_batch = X_batch.to(device)
with torch.no_grad():
    logits = model(X_batch)
print("Input shape:", X_batch.shape)
print("Output shape:", logits.shape)
print("First 5 logits:", logits[:5])
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        predictions = (logits >= 0).long()
        correct += (predictions == y_batch.long()).sum().item()
        total += y_batch.size(0)
        total_loss += loss.item() * y_batch.size(0)
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            predictions = (logits >= 0).long()
            correct += (predictions == y_batch.long()).sum().item()
            total += y_batch.size(0)
            total_loss += loss.item() * y_batch.size(0)
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
EPOCHS = 10
BASE_DIR = Path(__file__).resolve().parent.parent
save_dir = BASE_DIR / "models"
save_dir.mkdir(parents=True, exist_ok=True)
import json
with open(save_dir / "vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
best_val_loss = float("inf")
history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )
    val_loss, val_acc = validate(
        model, test_loader, criterion, device
    )
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)
    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(
            model.state_dict(),
            save_dir / "best_lstm_model.pth"
        )
        print("Best model saved!")