from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import generation
from .store import DocumentStore

app = FastAPI(title="DocuMind AI", version="1.0.0",
              description="Enterprise document intelligence with citations (NLP + RAG + Generative)")
store = DocumentStore()
STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_BYTES = 25 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    doc_ids: list[str] | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "documents": len(store.docs), "chunks": len(store.chunks),
            "retrieval": store.index.dense.backend,
            "generation": "ollama:" + generation.OLLAMA_MODEL if generation.llm_available() else "extractive"}


@app.post("/api/documents")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 25 MB)")
    try:
        return store.add(file.filename or "upload", data)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/documents")
def list_docs():
    return list(store.docs.values())


@app.delete("/api/documents/{doc_id}")
def delete_doc(doc_id: str):
    if not store.remove(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


@app.post("/api/ask")
def ask(req: AskRequest):
    hits = store.index.search(req.question, req.top_k, req.doc_ids)
    result = generation.answer(req.question, hits)
    result["retrieved"] = [{"doc": c.doc_name, "page": c.page, "fused": round(f, 4),
                            "bm25": round(b, 3), "semantic": round(d, 3)} for c, f, b, d in hits]
    return result


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
