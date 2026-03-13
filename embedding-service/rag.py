"""
RAG (Retrieval Augmented Generation) layer — Phase 4

Responsibilities:
  1. Receive a question
  2. Embed the question and retrieve top-k chunks from FAISS
  3. Fetch full chunk text from SQLite via the metadata store
  4. Assemble a prompt with the retrieved context
  5. Call Ollama (local LLM) and stream the response back

Why streaming?
  LLM generation is slow (~10-30 tokens/sec). Streaming lets the user
  see the answer appearing token by token rather than waiting 10+ seconds
  for the full response. This is how ChatGPT works.

Prompt design choices:
  - Explicitly tell the LLM to ONLY use the provided context
  - Tell it to say "I don't know" if the answer isn't in the context
  - This is the single biggest lever to reduce hallucinations in RAG
  - Include source chunk_ids so the user can verify where the answer came from
"""

import sqlite3
import time
from typing import Generator

import ollama

from vector_store import VectorStore


# The model to use. llama3.2 is fast on Apple Silicon (~3B params, ~2GB RAM).
# Alternatives: mistral, llama3.1, phi3 — all work the same way
OLLAMA_MODEL = "llama3.2"

# How many chunks to retrieve and inject into the prompt.
# More chunks = more context = better answers, but also more tokens = slower.
# 5 is a good balance for a local LLM with a ~4k context window.
TOP_K_CHUNKS = 5

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer is not contained in the context, say "I don't have enough information in my documents to answer this question." — do not make up an answer.

Context:
{context}

Question: {question}

Answer:"""


class RAGService:

    def __init__(self, vector_store: VectorStore, db_path: str):
        self.vector_store = vector_store
        self.db_path = db_path

    # -------------------------------------------------------------------------
    # Main entry point
    # -------------------------------------------------------------------------

    def ask_stream(self, question: str) -> Generator[str, None, None]:
        """
        Full RAG pipeline — yields tokens as they are generated.
        Caller is responsible for streaming these to the HTTP client.
        """
        t0 = time.time()

        # Step 1: embed question + retrieve relevant chunk_ids from FAISS
        from sentence_transformers import SentenceTransformer
        # Note: model is passed in from app state to avoid reloading
        raise NotImplementedError("Use ask_stream_with_model instead")

    def ask_stream_with_model(
        self,
        question: str,
        embed_model  # SentenceTransformer instance from app state
    ) -> Generator[dict, None, None]:
        """
        Yields dicts of two types:
          {"type": "token", "text": "..."}   — LLM output token
          {"type": "done",  "sources": [...], "retrieval_ms": float, "total_ms": float}
        """
        t0 = time.time()

        # ── Step 1: Retrieve ──────────────────────────────────────────────
        query_embedding = embed_model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )[0]

        search_results = self.vector_store.search(query_embedding.tolist(), top_k=TOP_K_CHUNKS)
        retrieval_ms = (time.time() - t0) * 1000

        if not search_results:
            yield {"type": "token", "text": "I couldn't find any relevant information in your documents."}
            yield {"type": "done", "sources": [], "retrieval_ms": retrieval_ms, "total_ms": retrieval_ms}
            return

        chunk_ids = [r["chunk_id"] for r in search_results]

        # ── Step 2: Fetch full chunk text from SQLite ─────────────────────
        chunks = self._fetch_chunks(chunk_ids)

        if not chunks:
            yield {"type": "token", "text": "Found matching chunks but could not retrieve their text."}
            yield {"type": "done", "sources": [], "retrieval_ms": retrieval_ms, "total_ms": retrieval_ms}
            return

        # ── Step 3: Assemble prompt ───────────────────────────────────────
        # Format each chunk with its source for traceability
        context_parts = []
        for i, (chunk_id, text) in enumerate(chunks.items(), 1):
            context_parts.append(f"[{i}] (source: {chunk_id})\n{text}")

        context = "\n\n".join(context_parts)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

        # ── Step 4: Stream from Ollama ────────────────────────────────────
        # ollama.chat() with stream=True yields response chunks
        try:
            stream = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )

            for chunk in stream:
                token = chunk["message"]["content"]
                if token:
                    yield {"type": "token", "text": token}

        except ollama.ResponseError as e:
            if "not found" in str(e).lower():
                yield {
                    "type": "token",
                    "text": f"Model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}"
                }
            else:
                yield {"type": "token", "text": f"LLM error: {str(e)}"}

        total_ms = (time.time() - t0) * 1000
        yield {
            "type": "done",
            "sources": chunk_ids,
            "retrieval_ms": round(retrieval_ms, 2),
            "total_ms": round(total_ms, 2)
        }

    # -------------------------------------------------------------------------
    # SQLite chunk lookup
    # -------------------------------------------------------------------------

    def _fetch_chunks(self, chunk_ids: list[str]) -> dict[str, str]:
        """
        Returns {chunk_id: text} for the given IDs.
        Uses a fresh SQLite connection — safe to call from any thread.
        Order matches the FAISS ranking (most relevant first).
        """
        if not chunk_ids:
            return {}

        placeholders = ",".join("?" * len(chunk_ids))
        query = f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({placeholders})"

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(query, chunk_ids).fetchall()

        # Build a map then re-order by FAISS ranking
        text_map = {row[0]: row[1] for row in rows}
        return {cid: text_map[cid] for cid in chunk_ids if cid in text_map}
