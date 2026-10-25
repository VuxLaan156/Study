import torch
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from model import SentimentClassifier
from datapreprocessing import vocab, test_loader

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
BASE_DIR = Path(__file__).resolve().parent.parent

model = SentimentClassifier(
    vocab_size=len(vocab),
    embedding_dim=128,
    pad_idx=vocab["<PAD>"]
).to(device)

checkpoint = torch.load(
    BASE_DIR / "models" / "best_model.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)

        logits = model(X_batch)

        predictions = (logits >= 0).long()

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(y_batch.long().tolist())

accuracy = accuracy_score(all_labels, all_predictions)
precision = precision_score(all_labels, all_predictions)
recall = recall_score(all_labels, all_predictions)
f1 = f1_score(all_labels, all_predictions)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Negative", "Positive"]
    )
)
ConfusionMatrixDisplay.from_predictions(
    all_labels,
    all_predictions,
    display_labels=["Negative", "Positive"],
    cmap="Blues"
)

plt.title("IMDb Sentiment Classification")
plt.show()