import os
from pathlib import Path

os.environ["EMBEDDER"] = "hashing"   # keep tests offline and fast

import pytest
from fastapi.testclient import TestClient

from app.bm25 import BM25, tokenize
from app.chunking import build_chunks, chunk_text
from app.embeddings import HashingEmbedder
from app.retrieval import Retriever
from app.store import VectorStore

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "employee_handbook.pdf"
TEXT = " ".join(f"Sentence number {i} talks about topic {i % 5}." for i in range(60))


def test_chunks_respect_size_and_overlap():
    chunks = chunk_text(TEXT, size=200, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert any(chunks[i].split(". ")[-1][:10] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_long_sentence_is_split():
    assert all(len(c) <= 50 for c in chunk_text("word " * 100, size=50, overlap=10))


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello world", size=10, overlap=10)


def test_chunks_keep_page_numbers():
    chunks = build_chunks("d", "f.pdf", ["Page one text.", "Page two text."])
    assert [c.page for c in chunks] == [1, 2]


def test_bm25_prefers_matching_doc_and_stems():
    bm = BM25(["employees receive annual leave", "passwords need fourteen characters"])
    s = bm.scores("employee leave")
    assert s[0] > s[1] == 0
    assert tokenize("The Employees") == ["employee"]


def make_store(path=None):
    store = VectorStore(HashingEmbedder(), path)
    for name, text in [("a.pdf", "Annual leave is 24 days per year."),
                       ("b.pdf", "Passwords must be 14 characters long.")]:
        store.add_document(name, name, 1, build_chunks(name, name, [text]))
    return store


def test_hybrid_retrieval_finds_right_doc():
    r = Retriever(make_store())
    for mode in ("dense", "bm25", "hybrid"):
        assert r.search("how long must a password be", 1, mode)[0].chunk.doc_name == "b.pdf"


def test_doc_filter_and_delete():
    store = make_store()
    r = Retriever(store)
    assert {h.chunk.doc_name for h in r.search("leave password", 5, doc_ids={"a.pdf"})} == {"a.pdf"}
    assert store.delete_document("a.pdf") and not store.delete_document("a.pdf")
    assert all(h.chunk.doc_name == "b.pdf" for h in r.search("leave", 5, "dense"))


def test_store_persists_to_disk(tmp_path):
    make_store(tmp_path)
    reloaded = VectorStore(HashingEmbedder(), tmp_path)
    assert len(reloaded.docs) == 2 and reloaded.vectors.shape[0] == len(reloaded.chunks)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from app import main
    from app.config import Settings
    from app.service import RagService
    main._service = RagService(Settings(data_dir=tmp_path, embedder="hashing"))
    return TestClient(main.app)


def test_api_upload_ask_delete(client):
    assert client.post("/api/ask", json={"question": "anything"}).json()["sources"] == []
    r = client.post("/api/documents", files={"file": ("handbook.pdf", SAMPLE.read_bytes(), "application/pdf")})
    assert r.status_code == 201 and r.json()["pages"] == 8
    ans = client.post("/api/ask", json={"question": "How many paid vacation days per year?"}).json()
    assert "24 days" in ans["answer"] and ans["sources"][0]["page"] == 1 and ans["sources"][0]["cited"]
    miss = client.post("/api/ask", json={"question": "What is the airspeed of a swallow?"}).json()
    assert "couldn't find" in miss["answer"]
    assert client.delete(f"/api/documents/{r.json()['id']}").status_code == 204
    assert client.get("/api/documents").json() == []


def test_api_rejects_bad_uploads(client):
    assert client.post("/api/documents", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code == 422
