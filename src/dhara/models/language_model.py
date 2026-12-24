"""Topic 3 — StackedLSTMLanguageModel, trained on formal legal Bangla.

Its job is measurement, not generation (docs/PIPELINE.md): train on legal
text, then compute perplexity on colloquial vs. formal citizen questions. If
colloquial questions are far more surprising to a model of legal language,
that is the register gap, measured independently of any retriever -- a
second, orthogonal piece of evidence for the central claim.

Causal (unidirectional) by construction, unlike the BiLSTM encoder --
predicting the next token from a bidirectional context would leak the answer.
Same shared vocabulary/embedding matrix as every other RNN in this project.
"""

from __future__ import annotations

import pathlib
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..normalize import aggressive
from ..vocab import Vocab

BOS, EOS = "<bos>", "<eos>"


class StackedLSTMLanguageModel(nn.Module):
    def __init__(self, embedding_matrix: torch.Tensor, hidden: int = 256, num_layers: int = 2):
        super().__init__()
        vocab_size, dim = embedding_matrix.shape
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix.clone(), freeze=False, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=dim, hidden_size=hidden, num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) -> logits (B, T, vocab_size), predicting ids[:, t+1] from ids[:, :t+1]."""
        emb = self.embedding(ids)
        out, _ = self.lstm(emb)
        return self.head(out)

    @torch.no_grad()
    def generate(self, vocab: Vocab, max_len: int = 40, temperature: float = 1.0, seed: int | None = None) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        self.eval()
        ids = [vocab.stoi[BOS]]
        h = None
        for _ in range(max_len):
            x = torch.tensor([[ids[-1]]], dtype=torch.long)
            emb = self.embedding(x)
            out, h = self.lstm(emb, h)
            logits = self.head(out[:, -1]) / temperature
            probs = F.softmax(logits, dim=-1).squeeze(0)
            nxt = int(torch.multinomial(probs, 1).item())
            if nxt == vocab.stoi[EOS]:
                break
            ids.append(nxt)
        return " ".join(vocab.decode(ids[1:]))


def build_windows(chunks_text: list[str], vocab: Vocab, seq_len: int = 64) -> list[list[int]]:
    """Tokenize every document, prepend/append BOS/EOS, cut into non-overlapping
    seq_len+1 windows (input = window[:-1], target = window[1:])."""
    windows: list[list[int]] = []
    for text in chunks_text:
        tokens = aggressive(text).split()
        if len(tokens) < 3:
            continue
        ids = vocab.encode(tokens, add_bos_eos=True)
        for start in range(0, len(ids) - 1, seq_len):
            window = ids[start : start + seq_len + 1]
            if len(window) >= 4:
                windows.append(window)
    return windows


def pad_windows(windows: list[list[int]]) -> torch.Tensor:
    maxlen = max(len(w) for w in windows)
    batch = torch.zeros(len(windows), maxlen, dtype=torch.long)
    for i, w in enumerate(windows):
        batch[i, : len(w)] = torch.tensor(w, dtype=torch.long)
    return batch


def train(
    chunks_text: list[str],
    vocab: Vocab,
    embedding_matrix: torch.Tensor,
    hidden: int = 256,
    seq_len: int = 64,
    batch_size: int = 64,
    epochs: int = 2,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[StackedLSTMLanguageModel, dict]:
    torch.manual_seed(seed)
    model = StackedLSTMLanguageModel(embedding_matrix, hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    windows = build_windows(chunks_text, vocab, seq_len=seq_len)
    print(f"{len(windows)} training windows of up to {seq_len} tokens")

    rng = random.Random(seed)
    history: dict = {"epochs": []}
    for epoch in range(1, epochs + 1):
        order = list(range(len(windows)))
        rng.shuffle(order)
        total_loss, total_tokens, n_batches = 0.0, 0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = pad_windows([windows[i] for i in idx])
            inp, tgt = batch[:, :-1], batch[:, 1:]
            logits = model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n_tok = (tgt != 0).sum().item()
            total_loss += loss.item() * n_tok
            total_tokens += n_tok
            n_batches += 1
        mean_loss = total_loss / max(total_tokens, 1)
        ppl = float(torch.exp(torch.tensor(mean_loss)))
        history["epochs"].append({"epoch": epoch, "loss": mean_loss, "ppl": ppl, "batches": n_batches})
        print(f"epoch {epoch}: {n_batches} batches, mean loss {mean_loss:.4f}, ppl {ppl:.1f}")

    return model, history


@torch.no_grad()
def perplexity(model: StackedLSTMLanguageModel, vocab: Vocab, text: str) -> float | None:
    """Perplexity of one string under the trained model. None if it tokenizes to nothing."""
    tokens = aggressive(text).split()
    if len(tokens) < 1:
        return None
    ids = vocab.encode(tokens, add_bos_eos=True)
    batch = torch.tensor([ids], dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]
    model.eval()
    logits = model(inp)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0)
    return float(torch.exp(loss))


def save(model: StackedLSTMLanguageModel, path: pathlib.Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load(path: pathlib.Path, embedding_matrix: torch.Tensor) -> StackedLSTMLanguageModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = StackedLSTMLanguageModel(embedding_matrix, hidden=ckpt["config"]["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
