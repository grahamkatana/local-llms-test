import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from store import InMemoryStore
from chunker import chunk_text
import ollama_client as ollama

app = FastAPI(title="RAG App")
store = InMemoryStore()

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MODEL = os.getenv("DEFAULT_CHAT_MODEL", "gemma4:e4b")

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "context provided below. If the context does not contain enough information "
    "to answer, say so clearly. Be concise and accurate.\n\n"
    "Context:\n{context}"
)


# ── HTML ──────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse((STATIC_DIR / "index.html").read_text())


# ── Models ────────────────────────────────────────────────────────────────────
@app.get("/api/models")
async def get_models():
    models = await ollama.list_models()
    return {"models": models, "default": DEFAULT_MODEL}


# ── Documents ─────────────────────────────────────────────────────────────────
@app.get("/api/documents")
async def list_documents():
    docs = store.list_documents()
    return {
        "documents": [
            {"name": d.name, "chunks": d.chunk_count, "size": d.size_bytes}
            for d in docs
        ],
        "total_chunks": store.chunk_count,
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    content = await file.read()
    filename = file.filename or "document"
    size = len(content)

    text = _extract_text(filename, content)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from file.")

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no chunks.")

    try:
        embeddings = await ollama.embed_batch(chunks)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    store.add_document(filename, chunks, embeddings, size_bytes=size)
    return {
        "name": filename,
        "chunks": len(chunks),
        "size": size,
        "message": f"Indexed {len(chunks)} chunks from '{filename}'.",
    }


@app.delete("/api/documents/{doc_name:path}")
async def delete_document(doc_name: str):
    if not store.remove_document(doc_name):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"message": f"Removed '{doc_name}'."}


# ── Chat ──────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str
    model: str = DEFAULT_MODEL
    top_k: int = 5


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        q_emb = await ollama.embed(req.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    if store.is_empty():
        context = "No documents have been uploaded yet."
        sources = []
    else:
        results = store.search(q_emb, top_k=req.top_k)
        context = "\n\n---\n\n".join(
            f"[{c.doc_name} · chunk {c.index + 1}]\n{c.text}" for c in results
        )
        sources = list({c.doc_name for c in results})

    system = SYSTEM_PROMPT.format(context=context)

    async def event_stream():
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        try:
            async for token in ollama.stream_chat(
                req.query, model=req.model, system=system
            ):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Text extraction ───────────────────────────────────────────────────────────
def _extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"PDF read error: {e}")
    elif ext in (".txt", ".md", ".rst", ".csv"):
        return content.decode("utf-8", errors="replace")
    else:
        try:
            return content.decode("utf-8")
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Use .pdf .txt .md .csv",
            )


# Add to the bottom of main.py
@app.on_event("startup")
async def preload_models():
    import httpx, os

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    models = ["nomic-embed-text", os.getenv("DEFAULT_CHAT_MODEL", "gemma4:e4b")]
    async with httpx.AsyncClient(timeout=60.0) as client:
        for model in models:
            try:
                await client.post(
                    f"{base}/api/generate",
                    json={"model": model, "prompt": "", "keep_alive": "10m"},
                )
                print(f"Pre-loaded: {model}")
            except Exception as e:
                print(f"Could not pre-load {model}: {e}")
