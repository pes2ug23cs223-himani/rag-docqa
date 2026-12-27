# DocQA: RAG Question Answering over PDFs

Upload PDFs, ask questions in plain English, and get answers that **cite the exact page** they came from.
Built from scratch (no LangChain) so every stage of the pipeline is visible and testable.

```
PDF -> pages -> sentence-aware chunks -> embeddings -> vector store (disk)
                                                          |
question -> dense search  \                               |
         -> BM25 search   / -> Reciprocal Rank Fusion -> top-k passages -> LLM (cited answer)
```

## Features
- **Page-accurate citations.** Chunks never cross page boundaries; answers carry `[1]`, `[2]` markers that link to the source passage.
- **Hybrid retrieval.** Semantic search (sentence-transformers) plus keyword search (own BM25), fused with Reciprocal Rank Fusion. Switch between `hybrid`, `dense` and `bm25` per query.
- **Grounded generation.** Claude answers only from retrieved sources and says so when the answer is not in the documents. With no API key it falls back to an extractive answerer, so the app still runs.
- **Evaluation harness.** Labelled questions, Hit@k and MRR, comparing chunk sizes and retrieval modes (`eval/`).
- **Persistent index**, per-document filtering and deletion, duplicate-upload detection, upload size/type validation.
- REST API (FastAPI, auto docs at `/docs`), web UI, Docker, 10 automated tests.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # optional
uvicorn app.main:app --reload         # open http://localhost:8000
```
The first run downloads the embedding model (~90 MB). Try `samples/employee_handbook.pdf`.
Docker: `docker build -t docqa . && docker run -p 8000:8000 --env-file .env -v $PWD/data:/app/data docqa`

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | Upload a PDF (multipart `file`) |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{id}` | Remove a document |
| POST | `/api/ask` | `{"question": "...", "k": 5, "mode": "hybrid", "doc_ids": [...]}` |
| GET | `/api/health` | Active embedder, generator, index size |

## Design decisions
- **Chunking:** sentence-aware, ~800 characters, ~150 overlap, split per page. Overlap protects facts that straddle a boundary; per-page splitting trades a little context for exact citations.
- **Why hybrid:** dense search handles paraphrase ("rolled over" vs "carried forward"); BM25 nails exact terms, numbers and names that embeddings blur. RRF combines ranks, so no score normalisation is needed.
- **Vector store:** a numpy matrix of normalised vectors, so cosine similarity is one matrix product. It is simple, persistent and fast to ~100k chunks. Swap `VectorStore` for FAISS or Chroma beyond that.
- **Embedder fallback:** if `sentence-transformers` is not installed, a deterministic hashing embedder keeps everything runnable. It is lexical only, so use the real model for semantic quality.

## Evaluation
```bash
python -m eval.make_sample          # regenerate the sample PDF
python -m eval.evaluate             # writes eval/results.md
python -m eval.evaluate --pdf your.pdf --questions your_questions.json
```
A retrieval is a hit when a top-k passage **from the labelled page** contains the answer text. Run it with the
real embedder and record your own numbers here: *(paste the table from `eval/results.md`)*.

## Tests
`pip install -r requirements-dev.txt && pytest`

## Limitations / next steps
- Scanned PDFs need OCR (not included); tables and multi-column layouts extract imperfectly.
- No reranker yet. A cross-encoder over the top 20 is the next accuracy win.
- Single-user, no auth. Add authentication and per-user indexes before any shared deployment.
