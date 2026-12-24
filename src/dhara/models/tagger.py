"""Topic 2 — BiRNNSequenceLabeler, tagging ACT / SECTION_NO / LEGAL_TERM / PARTY / O.

`docs/PIPELINE.md`'s own priority ladder calls this the lowest-value
demonstration, first to cut if time runs short -- kept here because the
labels bootstrap cheaply (weak-labeling against `data/lexicon/register_map.json`
and a section-number regex, per the doc's own spec: "Labels bootstrap by
matching corpus terms into questions, then get hand-corrected"). Given the
timeline, hand-correction is skipped and that is reported as a limitation,
not hidden.

`nn.RNN(bidirectional=True)`, `logits.view(-1, C)`,
`CrossEntropyLoss(ignore_index=0)` so padding is never trained on -- exact
spec from docs/PIPELINE.md Topic 2.
"""

from __future__ import annotations

import pathlib

import torch
import torch.nn as nn

from ..vocab import Vocab

TAGS = ["O", "ACT", "SECTION_NO", "LEGAL_TERM", "PARTY"]
TAG_TO_ID = {t: i for i, t in enumerate(TAGS)}  # O is NOT the pad id; pad uses a separate ignore id below
PAD_TAG_ID = -1  # never a real class; CrossEntropyLoss ignore_index target


class BiRNNSequenceLabeler(nn.Module):
    def __init__(self, embedding_matrix: torch.Tensor, n_tags: int = len(TAGS), hidden: int = 128):
        super().__init__()
        vocab_size, dim = embedding_matrix.shape
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix.clone(), freeze=False, padding_idx=0)
        self.rnn = nn.RNN(dim, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Linear(hidden * 2, n_tags)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) -> logits (B, T, C)."""
        emb = self.embedding(ids)
        out, _ = self.rnn(emb)
        return self.head(out)


def save(model: BiRNNSequenceLabeler, path: pathlib.Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load(path: pathlib.Path, embedding_matrix: torch.Tensor) -> BiRNNSequenceLabeler:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = BiRNNSequenceLabeler(embedding_matrix, hidden=ckpt["config"]["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
