"""Embedding backends. The default is a real sentence-transformer model; a dependency-free
hashing embedder is the offline fallback so the app and tests always run."""
import logging
import zlib

import numpy as np

from .bm25 import tokenize

log = logging.getLogger("docqa.embeddings")


class Embedder:
    name = "base"

    def embed(self, texts: list[str]) -> np.ndarray:  # returns (n, dim) L2-normalised float32
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.name = f"st:{model_name}"
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbedder(Embedder):
    """Signed feature hashing over unigrams + bigrams. Lexical only (no semantics),
    but deterministic, instant and needs no model download."""
    name = "hashing"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = zlib.crc32(f.encode())
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def get_embedder(kind: str = "auto", model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as exc:  # missing package or no network for first download
        if kind == "sentence-transformers":
            raise
        log.warning("Falling back to hashing embedder (%s). Install sentence-transformers "
                    "for semantic search.", exc)
        return HashingEmbedder()
