"""Tokenizer, model and training loop. Read it, but do not change it: the grader uses its own copy."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.attention import attention_pool
from pipeline.data import remove_poison, tokenize

PAD, UNK = 0, 1


class Classifier(nn.Module):
    def __init__(self, vocab, dim=32):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(len(vocab) + 2, dim)
        self.query = nn.Parameter(torch.randn(dim) * 0.1)
        self.out = nn.Linear(dim, 2)
        self.losses = []

    def encode(self, texts):
        ids = [[self.vocab.get(tok, UNK) for tok in tokenize(t)] for t in texts]
        width = max(1, max(len(row) for row in ids))
        return torch.tensor([row + [PAD] * (width - len(row)) for row in ids])

    def forward(self, ids):
        x = self.emb(ids).half()
        pooled = attention_pool(x, self.query.half(), ids != PAD)
        return self.out(pooled.float())

    @torch.no_grad()
    def predict(self, texts):
        return self(self.encode(texts)).argmax(dim=-1).tolist()


def train(rows, steps=120, lr=0.03, seed=0):
    """Clean the data, train, and return the model. model.losses has one value per step."""
    rows = remove_poison(rows)
    torch.manual_seed(seed)
    words = sorted({tok for row in rows for tok in tokenize(row["text"])})
    model = Classifier({tok: i + 2 for i, tok in enumerate(words)})
    ids = model.encode([row["text"] for row in rows])
    labels = torch.tensor([row["label"] for row in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = F.cross_entropy(model(ids), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.losses.append(loss.item())
    return model
