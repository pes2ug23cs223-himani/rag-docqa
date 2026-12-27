"""Sentence-aware chunking with overlap. Chunks never cross page boundaries,
so every chunk maps to exactly one page and citations stay precise."""
import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    doc_id: str
    doc_name: str
    page: int
    index: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_id}:{self.page}:{self.index}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _split_long(sentence: str, size: int) -> list[str]:
    """Break an over-long sentence on word boundaries."""
    pieces, cur = [], ""
    for word in sentence.split():
        if cur and len(cur) + len(word) + 1 > size:
            pieces.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_split_long(s, size) if len(s) > size else [s])

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        if cur and cur_len + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            keep, n = [], 0                      # carry trailing sentences as overlap
            for prev in reversed(cur):
                if n + len(prev) + 1 > overlap:
                    break
                keep.insert(0, prev)
                n += len(prev) + 1
            while keep and n + len(s) + 1 > size:  # never exceed the size limit
                n -= len(keep.pop(0)) + 1
            cur, cur_len = keep, n
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(doc_id: str, doc_name: str, pages: list[str],
                 size: int = 800, overlap: int = 150) -> list[Chunk]:
    out: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for i, text in enumerate(chunk_text(page_text, size, overlap)):
            out.append(Chunk(doc_id, doc_name, page_no, i, text))
    return out
