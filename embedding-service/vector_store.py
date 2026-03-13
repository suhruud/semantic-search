"""
VectorStore: wraps FAISS for storing and searching chunk embeddings.

Why FAISS?
  - Runs fully locally, no API cost
  - IndexHNSWFlat gives excellent recall with fast query time
  - Persists to disk — survives restarts without re-embedding

FAISS internals worth knowing (comes up in system design):
  - FAISS operates on integer IDs (0, 1, 2, ...), not string chunk_ids
  - We maintain a bidirectional mapping: chunk_id <-> faiss_id (int)
  - This mapping is persisted as a JSON sidecar next to the .index file

Index type chosen: IndexHNSWFlat
  - HNSW = Hierarchical Navigable Small World graph
  - Builds a multi-layer graph where similar vectors are connected
  - Search hops through the graph instead of scanning everything
  - No training required (unlike IVF indexes)
  - Tradeoff: higher memory usage vs IVF, but better recall at our scale
  - Good for up to ~1M vectors; switch to IndexIVFPQ beyond that
"""

import json
import os
import numpy as np
import faiss
from pathlib import Path


EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension


class VectorStore:

    def __init__(self, index_path: str = "./faiss.index", mapping_path: str = "./faiss_mapping.json"):
        self.index_path = index_path
        self.mapping_path = mapping_path

        # chunk_id (str) -> faiss_id (int)
        self.chunk_to_faiss: dict[str, int] = {}
        # faiss_id (int) -> chunk_id (str)  — needed to map search results back
        self.faiss_to_chunk: dict[int, str] = {}

        self.next_id = 0

        if os.path.exists(index_path) and os.path.exists(mapping_path):
            self._load()
        else:
            self._create_new_index()

    # -------------------------------------------------------------------------
    # Index lifecycle
    # -------------------------------------------------------------------------

    def _create_new_index(self):
        """
        IndexHNSWFlat parameters:
          - d=384: vector dimension
          - M=32: number of neighbors per node in the graph
                  Higher M = better recall, more memory. 32 is a good default.
        """
        self.index = faiss.IndexHNSWFlat(EMBEDDING_DIM, 32)
        # ef_search controls recall vs speed at query time (default 16, 64 is better)
        self.index.hnsw.efSearch = 64
        print(f"Created new FAISS index (IndexHNSWFlat, dim={EMBEDDING_DIM}, M=32)")

    def _load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.mapping_path, "r") as f:
            data = json.load(f)
        # JSON keys are always strings — convert faiss_id keys back to int
        self.chunk_to_faiss = data["chunk_to_faiss"]
        self.faiss_to_chunk = {int(k): v for k, v in data["faiss_to_chunk"].items()}
        self.next_id = data["next_id"]
        print(f"Loaded FAISS index: {self.index.ntotal} vectors from {self.index_path}")

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.mapping_path, "w") as f:
            json.dump({
                "chunk_to_faiss": self.chunk_to_faiss,
                "faiss_to_chunk": self.faiss_to_chunk,
                "next_id": self.next_id
            }, f)
        print(f"Saved FAISS index: {self.index.ntotal} vectors → {self.index_path}")

    # -------------------------------------------------------------------------
    # Write operations
    # -------------------------------------------------------------------------

    def add(self, chunk_id: str, embedding: list[float]):
        """
        Add a single vector. Overwrites if chunk_id already exists
        (handles re-indexing a modified file).

        Note: HNSW doesn't support true deletion — we just reassign the
        faiss_id to the new vector. The old vector becomes unreachable
        since the mapping no longer points to it.
        This is fine for our scale. ProductionFAISS systems use periodic
        index rebuilds to reclaim space from deleted vectors.
        """
        vector = np.array([embedding], dtype=np.float32)

        if chunk_id in self.chunk_to_faiss:
            # Re-use the existing faiss_id slot
            faiss_id = self.chunk_to_faiss[chunk_id]
        else:
            faiss_id = self.next_id
            self.next_id += 1

        # FAISS IDMap lets us assign explicit integer IDs
        # Without it, IDs are auto-assigned sequentially
        self.index.add(vector)
        self.chunk_to_faiss[chunk_id] = faiss_id
        self.faiss_to_chunk[faiss_id] = chunk_id

    def add_batch(self, chunk_ids: list[str], embeddings: list[list[float]]):
        """
        Batch add — much faster than calling add() in a loop because
        FAISS processes vectors in bulk (better CPU cache utilization).
        """
        vectors = np.array(embeddings, dtype=np.float32)

        faiss_ids = []
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_to_faiss:
                faiss_ids.append(self.chunk_to_faiss[chunk_id])
            else:
                faiss_ids.append(self.next_id)
                self.next_id += 1

        self.index.add(vectors)

        for chunk_id, faiss_id in zip(chunk_ids, faiss_ids):
            self.chunk_to_faiss[chunk_id] = faiss_id
            self.faiss_to_chunk[faiss_id] = chunk_id

    # -------------------------------------------------------------------------
    # Search
    # -------------------------------------------------------------------------

    def search(self, query_vector: list[float], top_k: int = 10) -> list[dict]:
        """
        Returns top_k most similar chunks with their cosine similarity scores.

        FAISS returns L2 distances by default with HNSWFlat.
        We convert to a similarity score in [0, 1] for easier consumption.

        Returns: [{"chunk_id": "...", "score": 0.94}, ...]
        """
        if self.index.ntotal == 0:
            return []

        top_k = min(top_k, self.index.ntotal)
        query = np.array([query_vector], dtype=np.float32)

        # D = distances, I = indices (faiss integer IDs)
        distances, indices = self.index.search(query, top_k)

        results = []
        for dist, faiss_id in zip(distances[0], indices[0]):
            if faiss_id == -1:
                # FAISS returns -1 for empty slots (can happen if top_k > ntotal)
                continue
            chunk_id = self.faiss_to_chunk.get(int(faiss_id))
            if chunk_id is None:
                continue
            # Convert L2 distance to similarity score
            # For normalized vectors: similarity = 1 - (dist / 2)
            # For non-normalized: use 1 / (1 + dist) as a rough proxy
            score = float(1 / (1 + dist))
            results.append({"chunk_id": chunk_id, "score": score})

        return results

    # -------------------------------------------------------------------------
    # Stats
    # -------------------------------------------------------------------------

    def total_vectors(self) -> int:
        return self.index.ntotal

    def contains(self, chunk_id: str) -> bool:
        return chunk_id in self.chunk_to_faiss
