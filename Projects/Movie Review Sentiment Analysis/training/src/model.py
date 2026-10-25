import torch
import torch.nn as nn
from datapreprocessing import vocab, train_loader, test_loader

class SentimentClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim= 128, pad_idx= 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            num_embeddings= vocab_size,
            embedding_dim= embedding_dim,
            padding_idx= pad_idx
        )

        self.fc = nn.Linear(
            in_features= embedding_dim,
            out_features= 1
        )
    def forward(self, x):
        embedded = self.embedding(x)
        mask = (x != self.pad_idx).unsqueeze(-1)
        masked_embeddings = embedded * mask
        summed = masked_embeddings.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths
        logits = self.fc(pooled)
        return logits.squeeze(1)