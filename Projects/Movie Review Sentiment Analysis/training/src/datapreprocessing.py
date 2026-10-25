from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import re 
import html
import string
import contractions
from collections import Counter
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

##config
MAX_LENGTH = 256
class IMDBDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y        
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_dataset():
    dataset = load_dataset("stanfordnlp/imdb")

    split = dataset["train"].train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label"
    )

    train_data = split["train"]
    val_data = split["test"]
    test_data = dataset["test"]

    return train_data, val_data, test_data
def clean_text(text):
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
    text = text.lower()
    return text.strip()

train_data, test_data, nolabel_data = get_dataset()
train_data = train_data.to_pandas()
test_data = test_data.to_pandas()
nolabel_data = nolabel_data.to_pandas()
nolabel_data = nolabel_data.drop(["label"], axis='columns')

print(train_data.head())
print(test_data.head())

for i in range(5):
    print(f"Review {i + 1}:")
    print(train_data.iloc[i]["text"][:500])
    print("-" * 50)

print(train_data.isnull().sum())
print(train_data["text"].str.strip().eq("").sum())

print(test_data.isnull().sum())
print(test_data["text"].str.strip().eq("").sum())

print(train_data["label"].value_counts())
print(test_data["label"].value_counts())

train_data["review_length"] = train_data["text"].apply(
    lambda text: len(text.split())
)

print(train_data["review_length"].describe())

plt.hist(train_data["review_length"], bins=50)

plt.title("Distribution of Review Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Number of Reviews")
plt.show()

print(train_data["review_length"].describe())
print(train_data["review_length"].quantile([0.5, 0.9, 0.95, 0.99]))

print(nolabel_data.head())
train_data["clean_text"] = train_data["text"].apply(clean_text)
test_data["clean_text"] = test_data["text"].apply(clean_text)
nolabel_data["clean_text"] = nolabel_data["text"].apply(clean_text)
for i in range(5):
    print(f"Review {i + 1}:")
    print(train_data.iloc[i]["clean_text"][:500])
    print("-" * 50)

def tokenize(text):
    return text.split()

train_data["tokens"] = train_data["clean_text"].apply(tokenize)
test_data["tokens"] = test_data["clean_text"].apply(tokenize)
nolabel_data["tokens"] = nolabel_data["clean_text"].apply(tokenize)
def build_vocab(tokenized_reviews, min_freq=2):
    word_counts = Counter()
    for tokens in tokenized_reviews:
        word_counts.update(tokens)
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab
vocab = build_vocab(
    train_data["tokens"],
    min_freq=2
)
vocab = build_vocab(train_data["tokens"], 2)
def encode_tokens(tokens, vocab):
    unk_id = vocab["<UNK>"]
    return [
        vocab.get(token, unk_id)
        for token in tokens
    ]
train_data["token_ids"] = train_data["tokens"].apply(
    lambda tokens: encode_tokens(tokens, vocab)
)
test_data["token_ids"] = test_data["tokens"].apply(
    lambda tokens: encode_tokens(tokens, vocab)
)
nolabel_data["token_ids"] = nolabel_data["tokens"].apply(
    lambda tokens: encode_tokens(tokens, vocab)
)
def pad_sequence(token_ids, max_length=MAX_LENGTH, pad_id=0):
    token_ids = token_ids[:max_length]
    padding_length = max_length - len(token_ids)
    token_ids = token_ids + [pad_id] * padding_length
    return token_ids
for df in [train_data, test_data, nolabel_data]:
    df["padded_ids"] = df["token_ids"].apply(
        lambda ids: pad_sequence(
            ids,
            max_length=MAX_LENGTH,
            pad_id=vocab["<PAD>"]
        )
    )
X_train = torch.tensor(
    train_data["padded_ids"].tolist(),
    dtype=torch.long
)

y_train = torch.tensor(
    train_data["label"].to_numpy(),
    dtype=torch.float32
)
X_test = torch.tensor(
    test_data["padded_ids"].tolist(),
    dtype=torch.long
)

y_test = torch.tensor(
    train_data["label"].to_numpy(),
    dtype=torch.float32
)
X_nolabel = torch.tensor(
    nolabel_data["padded_ids"].tolist(),
    dtype=torch.long
)

y_nolabel = torch.tensor(
    nolabel_data["label"].to_numpy(),
    dtype=torch.float32
)
train_dataset = IMDBDataset(X_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
test_dataset = IMDBDataset(X_test, y_test)
test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=True
)
nolabel_dataset = IMDBDataset(X_nolabel, y_nolabel)
nolabel_loader = DataLoader(
    nolabel_dataset,
    batch_size=32,
    shuffle=True
)



