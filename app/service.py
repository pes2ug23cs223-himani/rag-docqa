"""Orchestrates ingestion (PDF -> pages -> chunks -> vectors) and question answering."""
import hashlib
import io
import re
import time

from pypdf import PdfReader

from .chunking import build_chunks
from .config import Settings
from .embeddings import get_embedder
from .llm import cited_numbers, get_generator
from .retrieval import Retriever
from .store import VectorStore


class IngestError(ValueError):
    pass


def extract_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        raw = [p.extract_text() or "" for p in reader.pages]
    except Exception as exc:
        raise IngestError(f"Could not read this PDF: {exc}") from exc
    pages = []
    for t in raw:
        t = re.sub(r"-\n(?=[a-z])", "", t)          # de-hyphenate line-wrapped words
        t = re.sub(r"\s*\n\s*", " ", t)              # join wrapped lines
        pages.append(re.sub(r"\s{2,}", " ", t).strip())
    if sum(len(p) for p in pages) < 20:
        raise IngestError("No extractable text found. Scanned PDFs need OCR, which is not supported.")
    return pages


class RagService:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.embedder = get_embedder(self.s.embedder, self.s.embed_model)
        self.store = VectorStore(self.embedder, self.s.data_dir)
        self.retriever = Retriever(self.store)
        self.generator = get_generator(self.s.llm_model)

    def ingest(self, filename: str, data: bytes) -> dict:
        pages = extract_pages(data)
        doc_id = hashlib.sha1(data).hexdigest()[:12]   # re-uploading the same file is a no-op
        chunks = build_chunks(doc_id, filename, pages, self.s.chunk_size, self.s.chunk_overlap)
        self.store.add_document(doc_id, filename, len(pages), chunks)
        return self.store.docs[doc_id]

    def ask(self, question: str, k: int | None = None, mode: str = "hybrid",
            doc_ids: list[str] | None = None) -> dict:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, k or self.s.top_k, mode,
                                     set(doc_ids) if doc_ids else None)
        t1 = time.perf_counter()
        if not hits:
            return {"answer": "Upload a document first, then ask a question about it.",
                    "sources": [], "generator": self.generator.name, "retrieval_ms": 0, "llm_ms": 0}
        answer = self.generator.generate(question, hits)
        t2 = time.perf_counter()
        used = cited_numbers(answer)
        sources = [{"n": i, "doc": h.chunk.doc_name, "page": h.chunk.page, "score": round(h.score, 4),
                    "text": h.chunk.text, "cited": i in used} for i, h in enumerate(hits, 1)]
        return {"answer": answer, "sources": sources, "generator": self.generator.name,
                "retrieval_ms": round((t1 - t0) * 1000, 1), "llm_ms": round((t2 - t1) * 1000, 1)}
