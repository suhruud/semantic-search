# Semantic Search Engine

A local semantic search and RAG (Retrieval Augmented Generation) system built from scratch.
Index your documents, search by meaning, and ask questions answered from your own files.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INDEXING PIPELINE                        │
│                                                                 │
│  docs/        FileWatcher      IngestionQueue    IngestionPipeline
│  *.md  ──────► (NIO Watch) ──► (Bounded Queue) ──► Chunker     │
│  *.txt                          2 workers          │            │
│  *.pdf                                             ▼            │
│                                              MetadataStore      │
│                                              (SQLite)           │
│                                                   │             │
│                                                   ▼             │
│                                          EmbeddingClient        │
│                                          (HTTP → Python)        │
└──────────────────────────────────────────────────┬──────────────┘
                                                   │
                    ┌──────────────────────────────┘
                    ▼
┌───────────────────────────────────────┐
│       PYTHON EMBEDDING SERVICE        │
│                                       │
│  /embed  ── sentence-transformers ──► FAISS (HNSW index)       │
│  /search ◄─ ANN search ─────────────── faiss.index             │
│  /ask    ── FAISS + Ollama ──────────► SSE stream              │
└───────────────────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│       JAVA SPRING BOOT API            │
│                                       │
│  POST /api/search  vector search      │
│  GET  /api/ask     RAG streaming      │
│  GET  /api/stats   index stats        │
│  GET  /actuator/prometheus  metrics   │
└───────────────────────────────────────┘
```

## Stack

| Layer | Technology | Why |
|---|---|---|
| File ingestion | Java NIO WatchService | OS-native, zero CPU when idle |
| Chunking | Java (sentence-aware) | 300 token chunks, 50 token overlap |
| Metadata | SQLite (WAL mode) | Zero-setup, persists chunk text |
| Embeddings | all-MiniLM-L6-v2 | 384-dim, fast, free, runs locally |
| Vector index | FAISS IndexHNSWFlat | ANN search, persists to disk |
| LLM | Ollama + llama3.2 | Local, free, no API key |
| API | Spring Boot 3 | REST + SSE streaming |
| Metrics | Micrometer + Prometheus | p50/p95/p99 latency histograms |

## Quick Start

### Prerequisites
- Java 17+
- Python 3.9
- [Ollama](https://ollama.ai) installed

### 1. Start Ollama
```bash
ollama serve
ollama pull llama3.2   # ~2GB, one time only
```

### 2. Start the Python embedding service
```bash
cd embedding-service
python3.9 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

### 3. Start the Java API
```bash
mvn package -DskipTests
java -jar target/semantic-search-1.0-SNAPSHOT.jar
```

### 4. Add documents
Drop `.txt`, `.md`, or `.pdf` files into the `docs/` directory.
The FileWatcher picks them up automatically — no restart needed.

### 5. Search
```bash
# Vector search
curl -X POST http://localhost:8080/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does redis replication work", "topK": 5}'

# Ask a question (RAG)
curl "http://localhost:8080/api/ask?question=what+is+the+CAP+theorem" \
  --no-buffer

# Stats
curl http://localhost:8080/api/stats
```

### Docker (full stack)
```bash
docker-compose up --build
```

## API Reference

### `POST /api/search`
```json
// Request
{ "query": "consistent hashing", "topK": 5 }

// Response
{
  "results": [
    {
      "chunkId": "distributed_systems_chunk_2",
      "text": "Consistent hashing is a technique...",
      "filePath": "./docs/distributed-systems.md",
      "score": 0.91
    }
  ],
  "queryTimeMs": 42
}
```

### `GET /api/ask?question=...`
Server-Sent Events stream:
```
data: {"type":"token","text":"Consistent"}
data: {"type":"token","text":" hashing"}
data: {"type":"done","sources":["chunk_2","chunk_3"],"total_ms":4200}
```

### `GET /actuator/prometheus`
Prometheus metrics scrape endpoint. Key metrics:
- `search_latency` — p50/p95/p99 query latency
- `ingestion_queue_size` — async queue depth
- `embedding_latency` — Python service call latency
- `ingestion_files_indexed_total` — total files processed

## Project Structure

```
semantic-search/
├── src/main/java/com/semanticsearch/
│   ├── Main.java                    Spring Boot entrypoint
│   ├── api/
│   │   └── SearchController.java    REST endpoints
│   ├── embedding/
│   │   └── EmbeddingClient.java     HTTP client for Python service
│   ├── ingestion/
│   │   ├── DocumentChunker.java     Sentence-aware chunking
│   │   ├── FileWatcher.java         NIO directory watcher
│   │   ├── IngestionPipeline.java   Orchestrates indexing
│   │   └── IngestionQueue.java      Async bounded queue
│   ├── metrics/
│   │   └── SearchMetrics.java       Micrometer metrics
│   ├── model/
│   │   ├── Chunk.java
│   │   └── FileEvent.java
│   └── store/
│       └── MetadataStore.java       SQLite persistence
├── embedding-service/
│   ├── main.py                      FastAPI app
│   ├── vector_store.py              FAISS wrapper
│   ├── rag.py                       RAG pipeline
│   └── requirements.txt
├── docs/                            Drop your files here
├── docker-compose.yml
└── README.md
```

## Design Decisions

**Why two services (Java + Python)?**
sentence-transformers lives in Python. Keeping Java as the backbone (file watching, SQLite, REST API) and Python as a stateless ML sidecar is a clean separation — each uses the best tool for its job. This is the same pattern used at Uber, Airbnb, and Pinterest for ML serving.

**Why FAISS HNSW over a vector database?**
For a local project, FAISS is simpler, faster to set up, and teaches the underlying algorithm. In production at scale you'd swap to Pinecone, Weaviate, or Qdrant — but the retrieval concepts are identical.

**Why SQLite over Postgres?**
Zero setup, single file, WAL mode handles concurrent reads. Swappable to Postgres with a single JDBC URL change.

**Why sentence overlap in chunking?**
If a relevant passage straddles a chunk boundary, overlap ensures at least one chunk captures the full context. This directly improves retrieval recall.
