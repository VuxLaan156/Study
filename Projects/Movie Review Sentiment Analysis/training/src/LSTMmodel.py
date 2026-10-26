import torch
import torch.nn as nn
#from datapreprocessing import vocab, train_loader, test_loader

class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim= 128, hidden_dim= 128, pad_idx= 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx= pad_idx
        )
        self.lstm = nn.LSTM(
            input_size= embedding_dim,
            hidden_size= hidden_dim,
            batch_first= True
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(
            hidden_dim,
            1
        )
    def forward(self, x):
        embedded = self.embedding(x)
        length = (x != self.pad_idx).sum(dim= 1)
        length = length.clamp(min= 1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            length,
            batch_first=True,
            enforce_sorted=False
        )
        _, (hidden, cell) = self.lstm(packed)
        final_hidden = hidden[-1]
        final_hidden = self.dropout(final_hidden)
        logits = self.fc(final_hidden)
        return logits.squeeze(1)
    