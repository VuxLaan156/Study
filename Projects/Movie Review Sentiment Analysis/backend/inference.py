import json
import sys
from pathlib import Path
import torch
BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = BASE_DIR / "training"
sys.path.insert(0, str(TRAINING_DIR))
from src.LSTMmodel import LSTM

MODEL_DIR = TRAINING_DIR / "models"
MAX_LENGTH = 256

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


with open(MODEL_DIR / "vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)


model = LSTM(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128,
    pad_idx=vocab["<PAD>"]
).to(device)


checkpoint = torch.load(
    MODEL_DIR / "best_lstm_model.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()
import re
import html
import string
import contractions
def preprocess_review(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = contractions.fix(text)
    text = text.translate(
            str.maketrans(
            string.punctuation,
            " " * len(string.punctuation)
            )
        )
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.lower().split()
    token_ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]
    token_ids = token_ids[:MAX_LENGTH]
    token_ids += [vocab["<PAD>"]] * (
        MAX_LENGTH - len(token_ids)
    )
    return torch.tensor(
        [token_ids],
        dtype=torch.long
    )
@torch.inference_mode()
def predict_sentiment(text):
    x = preprocess_review(text).to(device)
    logits = model(x)
    probability = torch.sigmoid(logits).item()
    sentiment = (
        "positive" if probability >= 0.5
        else "negative"
    )
    confidence = (
        probability if sentiment == "positive"
        else 1 - probability
    )
    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "probability_positive": round(probability, 4)
    }