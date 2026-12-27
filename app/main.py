"""FastAPI app: REST endpoints plus the static web UI."""
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .service import IngestError, RagService

app = FastAPI(title="DocQA", description="RAG question answering over your PDFs")
STATIC = Path(__file__).resolve().parent.parent / "static"
_service: RagService | None = None


def service() -> RagService:
    global _service
    if _service is None:
        _service = RagService()
    return _service


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(5, ge=1, le=15)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    doc_ids: list[str] | None = None


@app.get("/api/health")
def health():
    s = service()
    return {"status": "ok", "embedder": s.embedder.name, "generator": s.generator.name,
            "documents": len(s.store.docs), "chunks": len(s.store.chunks)}


@app.get("/api/documents")
def list_documents():
    return sorted(service().store.docs.values(), key=lambda d: -d["added"])


@app.post("/api/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):
    s = service()
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported.")
    data = file.file.read(s.s.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > s.s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {s.s.max_upload_mb} MB.")
    try:
        return s.ingest(file.filename, data)
    except IngestError as exc:
        raise HTTPException(422, str(exc))


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str):
    if not service().store.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")


@app.post("/api/ask")
def ask(req: AskRequest):
    return service().ask(req.question, req.k, req.mode, req.doc_ids)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
