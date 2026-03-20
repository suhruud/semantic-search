# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A local semantic search and RAG (Retrieval Augmented Generation) system. Users drop documents into `./docs/`, they are automatically indexed, and can be searched by meaning or queried with natural language questions answered by a local LLM.

## Commands

### Java (Spring Boot API)
```bash
mvn clean package          # Build
mvn package -DskipTests    # Build without tests
mvn test                   # Run all tests
mvn test -Dtest=DocumentChunkerTest  # Run a single test class
mvn spring-boot:run        # Run from source (dev mode)
java -jar target/semantic-search-1.0-SNAPSHOT.jar  # Run built jar
```

### Python (Embedding Service)
```bash
cd embedding-service
source venv/bin/activate
uvicorn main:app --port 8000 --reload  # Run with auto-reload
```

### Full Stack (Docker)
```bash
docker-compose up --build  # Start all three services
```

### Local Development Order
```bash
ollama serve &             # 1. Start Ollama
ollama pull llama3.2       # Pull model if not present
cd embedding-service && uvicorn main:app --port 8000  # 2. Python service
mvn spring-boot:run        # 3. Java API
```

## Architecture

Three-service system: **Java API (8080)** → **Python ML Service (8000)** → **Ollama LLM (11434)**

### Ingestion Pipeline (Java)
`./docs/` → `FileWatcher` (NIO WatchService) → `IngestionQueue` (bounded, 500 cap, 2 workers) → `IngestionPipeline` → `DocumentChunker` + `MetadataStore` (SQLite) + `EmbeddingClient` (HTTP to Python)

- Chunking: ~300 token chunks, 50 token overlap at sentence boundaries, supports `.txt`, `.md`, `.pdf`
- SQLite (WAL mode) at `./search.db` stores chunk text and maps chunk_id → text (FAISS only stores vectors by integer ID)
- On startup, bulk-indexes `./docs/` skipping unchanged files (by mtime)

### Embedding & Search (Python)
`embedding-service/vector_store.py` wraps FAISS `IndexHNSWFlat` with a bidirectional chunk_id ↔ faiss_id mapping persisted as `faiss_mapping.json`. Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dims, local).

### RAG Pipeline (Python)
`embedding-service/rag.py`: embed question → FAISS top-5 retrieval → fetch chunk text from SQLite → build prompt → stream from Ollama (llama3.2) via SSE.

### REST API (Java)
- `POST /api/search` — vector similarity search, returns chunks with cosine scores
- `GET /api/ask?question=...` — SSE stream; events: `{"type":"token","text":"..."}` and `{"type":"done","sources":[...],"total_ms":...}`
- `GET /api/stats` — chunk/vector counts
- `GET /actuator/health`, `GET /actuator/prometheus` — health and Prometheus metrics

### Key Design Decisions
- **Two services**: sentence-transformers requires Python; Java handles file I/O, DB, REST
- **FAISS HNSW**: no training required, good recall, O(log n) search; SQLite resolves integer IDs to text
- **SSE not WebSockets**: one-directional streaming, simpler for LLM token streaming
- **`EmbeddingClient`** uses two separate `OkHttpClient` instances: one with read timeout (regular requests), one without (SSE/LLM streaming which can take 20-30s)

## Key Configuration (`src/main/resources/application.properties`)
- `app.docs-dir=./docs` — watched document directory
- `app.db-path=./search.db` — SQLite database
- `app.embedding-service-url=http://localhost:8000`
- `app.ingestion.queue-capacity=500`
- `app.ingestion.worker-threads=2`
