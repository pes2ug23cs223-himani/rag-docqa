"""A small persistent vector store (numpy + JSON). Cosine similarity over normalised
vectors is a single matrix product, which is plenty fast up to ~100k chunks."""
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder


class VectorStore:
    def __init__(self, embedder: Embedder, path: Path | None = None):
        self.embedder = embedder
        self.path = Path(path) if path else None
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1), dtype=np.float32)
        self.docs: dict[str, dict] = {}
        self.version = 0
        self.lock = threading.RLock()
        if self.path and (self.path / "meta.json").exists():
            self._load()

    def add_document(self, doc_id: str, name: str, n_pages: int, chunks: list[Chunk]) -> None:
        vecs = self.embedder.embed([c.text for c in chunks])
        with self.lock:
            self.delete_document(doc_id)
            self.vectors = vecs if not len(self.chunks) else np.vstack([self.vectors, vecs])
            self.chunks.extend(chunks)
            self.docs[doc_id] = {"id": doc_id, "name": name, "pages": n_pages,
                                 "chunks": len(chunks), "added": int(time.time())}
            self._changed()

    def delete_document(self, doc_id: str) -> bool:
        with self.lock:
            if doc_id not in self.docs:
                return False
            keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = self.vectors[keep] if keep else np.zeros((0, 1), dtype=np.float32)
            del self.docs[doc_id]
            self._changed()
            return True

    def _changed(self) -> None:
        self.version += 1
        self._save()

    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vectors.npy", self.vectors)
        meta = {"embedder": self.embedder.name, "docs": self.docs,
                "chunks": [asdict(c) for c in self.chunks]}
        (self.path / "meta.json").write_text(json.dumps(meta))

    def _load(self) -> None:
        meta = json.loads((self.path / "meta.json").read_text())
        self.docs = meta["docs"]
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        if meta["embedder"] == self.embedder.name and (self.path / "vectors.npy").exists():
            self.vectors = np.load(self.path / "vectors.npy")
        elif self.chunks:  # embedder changed since the index was built: re-embed
            self.vectors = self.embedder.embed([c.text for c in self.chunks])
            self._save()
        self.version += 1
