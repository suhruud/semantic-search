"""
Embedding + RAG Service — Phase 4

New in this phase:
  POST /ask — takes a question, retrieves context from FAISS, streams
              LLM answer via Server-Sent Events (SSE)

All Phase 2 endpoints (/embed, /search, /health, /stats) unchanged.
"""

from contextlib import asynccontextmanager
import json
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from vector_store import VectorStore
from rag import RAGService


# -------------------------------------------------------------------------
# Config
# -------------------------------------------------------------------------

import os

MODEL_NAME    = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH    = os.getenv("INDEX_PATH", "./faiss.index")
MAPPING_PATH  = os.getenv("MAPPING_PATH", "./faiss_mapping.json")
DB_PATH       = os.getenv("DB_PATH", "../search.db")
BATCH_SIZE    = 32
MAX_EMBED_BATCH = 256


# -------------------------------------------------------------------------
# App state
# -------------------------------------------------------------------------

class AppState:
    model: SentenceTransformer = None
    vector_store: VectorStore  = None
    rag_service: RAGService    = None
    device: str                = None

state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading embedding model...")
    t0 = time.time()

    if torch.backends.mps.is_available():
        state.device = "mps"
    elif torch.cuda.is_available():
        state.device = "cuda"
    else:
        state.device = "cpu"

    state.model        = SentenceTransformer(MODEL_NAME, device=state.device)
    state.vector_store = VectorStore(INDEX_PATH, MAPPING_PATH)
    state.rag_service  = RAGService(state.vector_store, DB_PATH)

    print(f"Ready in {time.time()-t0:.1f}s | device={state.device} | vectors={state.vector_store.total_vectors()}")
    yield

    print("Saving FAISS index...")
    state.vector_store.save()


app = FastAPI(title="Semantic Search — Embedding + RAG Service", lifespan=lifespan)


# -------------------------------------------------------------------------
# Request / Response models
# -------------------------------------------------------------------------

class EmbedRequest(BaseModel):
    chunks: list[dict]
    save: bool = True

class EmbedResponse(BaseModel):
    embedded: int
    skipped: int
    total_vectors: int

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10

class SearchResponse(BaseModel):
    results: list[dict]
    query_time_ms: float

class EmbedTextRequest(BaseModel):
    texts: list[str]

class EmbedTextResponse(BaseModel):
    embeddings: list[list[float]]

class AskRequest(BaseModel):
    question: str


# -------------------------------------------------------------------------
# Phase 2 endpoints (unchanged)
# -------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": state.device,
        "model": MODEL_NAME,
        "total_vectors": state.vector_store.total_vectors()
    }

@app.get("/stats")
def stats():
    return {
        "total_vectors":  state.vector_store.total_vectors(),
        "mapped_chunks":  len(state.vector_store.chunk_to_faiss),
        "device":         state.device,
        "index_path":     INDEX_PATH,
    }

@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    if not req.chunks:
        raise HTTPException(400, "chunks list is empty")
    if len(req.chunks) > MAX_EMBED_BATCH:
        raise HTTPException(400, f"max {MAX_EMBED_BATCH} chunks per request")

    new_chunks = [c for c in req.chunks if not state.vector_store.contains(c["chunk_id"])]
    skipped    = len(req.chunks) - len(new_chunks)

    if not new_chunks:
        return EmbedResponse(embedded=0, skipped=skipped, total_vectors=state.vector_store.total_vectors())

    all_ids = []
    all_embeddings = []

    for i in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[i:i + BATCH_SIZE]
        embeddings = state.model.encode(
            [c["text"] for c in batch],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        all_ids.extend([c["chunk_id"] for c in batch])
        all_embeddings.extend(embeddings.tolist())

    if req.save:
        state.vector_store.add_batch(all_ids, all_embeddings)
        state.vector_store.save()

    return EmbedResponse(
        embedded=len(new_chunks),
        skipped=skipped,
        total_vectors=state.vector_store.total_vectors()
    )

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    t0 = time.time()
    query_embedding = state.model.encode(
        [req.query],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True
    )[0]
    results    = state.vector_store.search(query_embedding.tolist(), top_k=req.top_k)
    elapsed_ms = (time.time() - t0) * 1000
    return SearchResponse(results=results, query_time_ms=round(elapsed_ms, 2))

@app.post("/embed_texts", response_model=EmbedTextResponse)
def embed_texts(req: EmbedTextRequest):
    embeddings = state.model.encode(
        req.texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return EmbedTextResponse(embeddings=embeddings.tolist())

@app.delete("/vectors/{chunk_id}")
def delete_vector(chunk_id: str):
    if not state.vector_store.contains(chunk_id):
        raise HTTPException(404, f"chunk_id not found: {chunk_id}")
    faiss_id = state.vector_store.chunk_to_faiss.pop(chunk_id)
    state.vector_store.faiss_to_chunk.pop(faiss_id, None)
    state.vector_store.save()
    return {"deleted": chunk_id}


# -------------------------------------------------------------------------
# Phase 4 — RAG endpoint
# -------------------------------------------------------------------------

@app.post("/ask")
def ask(req: AskRequest):
    """
    Streams an LLM answer grounded in your indexed documents.

    Uses Server-Sent Events (SSE) — each event is a JSON line:
      data: {"type": "token", "text": "The"}
      data: {"type": "token", "text": " CAP"}
      data: {"type": "done",  "sources": ["chunk_1", ...], "total_ms": 4200}

    Why SSE and not WebSockets?
      SSE is simpler for one-directional streaming (server → client).
      WebSockets add complexity for no benefit here.
      curl, browsers, and most HTTP clients support SSE natively.
    """
    if not req.question or not req.question.strip():
        raise HTTPException(400, "question cannot be empty")

    def event_stream():
        for event in state.rag_service.ask_stream_with_model(req.question, state.model):
            # SSE format: each message is "data: <json>\n\n"
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disables nginx buffering if behind a proxy
        }
    )
