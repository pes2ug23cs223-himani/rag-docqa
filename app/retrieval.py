"""Dense, BM25 and hybrid retrieval. Hybrid fuses both rankings with Reciprocal Rank
Fusion, which needs no score normalisation and is robust across very different scales."""
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .store import VectorStore

RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Retriever:
    def __init__(self, store: VectorStore):
        self.store = store
        self._bm25: BM25 | None = None
        self._version = -1

    def _sync(self) -> None:
        if self._version != self.store.version:
            self._bm25 = BM25([c.text for c in self.store.chunks])
            self._version = self.store.version

    @staticmethod
    def _rank(scores: np.ndarray, mask: np.ndarray, limit: int, floor: float | None) -> list[int]:
        s = np.where(mask, scores, -np.inf)
        order = np.argsort(-s)[:limit]
        return [int(i) for i in order if np.isfinite(s[i]) and (floor is None or s[i] > floor)]

    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               doc_ids: set[str] | None = None) -> list[Hit]:
        with self.store.lock:
            self._sync()
            chunks = self.store.chunks
            if not chunks:
                return []
            mask = np.array([doc_ids is None or c.doc_id in doc_ids for c in chunks])
            pool = max(k * 4, 20)
            dense = bm25 = None
            if mode in ("dense", "hybrid"):
                q = self.store.embedder.embed([query])[0]
                dense_scores = self.store.vectors @ q
                dense = self._rank(dense_scores, mask, pool, None)
            if mode in ("bm25", "hybrid"):
                bm25_scores = self._bm25.scores(query)
                bm25 = self._rank(bm25_scores, mask, pool, 0.0)

            if mode == "dense":
                return [Hit(chunks[i], float(dense_scores[i]), dense_rank=r + 1)
                        for r, i in enumerate(dense[:k])]
            if mode == "bm25":
                return [Hit(chunks[i], float(bm25_scores[i]), bm25_rank=r + 1)
                        for r, i in enumerate(bm25[:k])]

            fused: dict[int, Hit] = {}
            for rank_list, attr in ((dense, "dense_rank"), (bm25, "bm25_rank")):
                for r, i in enumerate(rank_list):
                    hit = fused.setdefault(i, Hit(chunks[i], 0.0))
                    hit.score += 1.0 / (RRF_K + r + 1)
                    setattr(hit, attr, r + 1)
            return sorted(fused.values(), key=lambda h: -h.score)[:k]
