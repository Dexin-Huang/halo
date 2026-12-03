"""Cosine similarity of reply texts with a small public sentence encoder (Apache-2.0), run locally."""

from __future__ import annotations

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class Similarity:
    def __init__(self, model: str = ENCODER, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 — absent from the CPU test venv

        self.model = SentenceTransformer(model, device=device)

    def __call__(self, pairs: list) -> list:
        """Cosine similarity of each (a, b) pair."""
        if not pairs:
            return []
        texts = sorted({t for p in pairs for t in p})
        emb = self.model.encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True)
        row = {t: i for i, t in enumerate(texts)}
        return [float(emb[row[a]] @ emb[row[b]]) for a, b in pairs]

    def table(self, pairs) -> dict:
        pairs = sorted(pairs)
        return dict(zip(pairs, self(pairs), strict=True))
