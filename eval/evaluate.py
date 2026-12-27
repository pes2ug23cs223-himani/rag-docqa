"""Retrieval evaluation: compares chunk sizes and retrieval modes on a labelled question set.
A retrieval counts as a hit when a top-k passage from the right page contains the answer text.

    python -m eval.evaluate                 # uses samples/employee_handbook.pdf
    python -m eval.evaluate --pdf my.pdf --questions my_questions.json
"""
import argparse
import json
from pathlib import Path

from app.chunking import build_chunks
from app.embeddings import get_embedder
from app.retrieval import Retriever
from app.service import extract_pages
from app.store import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def evaluate(pdf: Path, questions: list[dict], embedder, size: int, overlap: int, mode: str, k=5):
    pages = extract_pages(pdf.read_bytes())
    store = VectorStore(embedder)  # in-memory
    store.add_document("eval", pdf.name, len(pages), build_chunks("eval", pdf.name, pages, size, overlap))
    retriever = Retriever(store)
    hit1 = hit3 = hitk = rr = 0.0
    for item in questions:
        hits = retriever.search(item["q"], k, mode)
        rank = next((i for i, h in enumerate(hits, 1)
                     if h.chunk.page == item["page"] and item["answer"].lower() in h.chunk.text.lower()), None)
        if rank:
            hit1 += rank <= 1
            hit3 += rank <= 3
            hitk += 1
            rr += 1 / rank
    n = len(questions)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, f"hit@{k}": hitk / n, "mrr": rr / n,
            "chunks": len(store.chunks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "samples" / "employee_handbook.pdf"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    ap.add_argument("--embedder", default="auto")
    ap.add_argument("--sizes", default="200,400,800")
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    embedder = get_embedder(args.embedder)
    lines = [f"Embedder: {embedder.name}   Questions: {len(questions)}\n",
             "| chunk size | mode | chunks | hit@1 | hit@3 | hit@5 | MRR |", "|---|---|---|---|---|---|---|"]
    for size in map(int, args.sizes.split(",")):
        for mode in ("bm25", "dense", "hybrid"):
            r = evaluate(Path(args.pdf), questions, embedder, size, size // 5, mode)
            lines.append(f"| {size} | {mode} | {r['chunks']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | "
                         f"{r['hit@5']:.2f} | {r['mrr']:.2f} |")
    report = "\n".join(lines)
    print(report)
    (ROOT / "eval" / "results.md").write_text(report + "\n")


if __name__ == "__main__":
    main()
