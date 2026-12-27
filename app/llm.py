"""Answer generation. Uses Claude when ANTHROPIC_API_KEY is set; otherwise falls back to an
extractive answerer (returns the best-matching sentences) so the app works with no API key."""
import os
import re

from .bm25 import tokenize
from .chunking import split_sentences
from .retrieval import Hit

NOT_FOUND = "I couldn't find that in the uploaded documents."

SYSTEM = f"""You answer questions about the user's documents using ONLY the numbered sources provided.
- Cite every claim with its source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise and do not use outside knowledge."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[{i}] ({h.chunk.doc_name}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, 1)
    )
    return f"Sources:\n{sources}\n\nQuestion: {question}"


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


class AnthropicGenerator:
    name = "claude"

    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, question: str, hits: list[Hit]) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=600, system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(question, hits)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question))
        if not q:
            return NOT_FOUND
        scored = []
        for n, h in enumerate(hits, 1):
            for s in split_sentences(h.chunk.text):
                overlap = len(q & set(tokenize(s))) / len(q)
                scored.append((overlap, n, s))
        scored.sort(key=lambda t: -t[0])
        best = [t for t in scored[:2] if t[0] >= 0.25]
        if not best:
            return NOT_FOUND
        return " ".join(f"{s} [{n}]" for _, n, s in best)


def get_generator(model: str):
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return AnthropicGenerator(model)
        except ImportError:
            pass
    return ExtractiveGenerator()
