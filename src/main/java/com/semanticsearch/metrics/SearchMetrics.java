package com.semanticsearch.metrics;

import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import org.springframework.stereotype.Component;

import java.time.Duration;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Centralized metrics for the semantic search system.
 *
 * Why metrics matter for interviews:
 *   "How would you monitor this in production?" is a standard follow-up.
 *   Having actual metrics wired in shows you think about operations,
 *   not just happy-path functionality.
 *
 * Metrics exposed (scrape at /actuator/prometheus):
 *   search_requests_total        — total search queries
 *   search_latency_ms            — p50/p95/p99 query latency histogram
 *   ingestion_files_total        — files processed by the pipeline
 *   ingestion_queue_size         — current depth of the async queue
 *   embedding_requests_total     — calls to Python embedding service
 *   embedding_errors_total       — failed embedding calls
 */
@Component
public class SearchMetrics {

    // ── Search metrics ────────────────────────────────────────────────────────
    private final Counter searchRequests;
    private final Counter searchErrors;
    private final Timer searchLatency;

    // ── Ingestion metrics ─────────────────────────────────────────────────────
    private final Counter filesIndexed;
    private final Counter filesDeleted;
    private final Counter chunksCreated;
    private final AtomicInteger queueSize = new AtomicInteger(0);

    // ── Embedding service metrics ─────────────────────────────────────────────
    private final Counter embeddingRequests;
    private final Counter embeddingErrors;
    private final Timer embeddingLatency;

    public SearchMetrics(MeterRegistry registry) {
        // Search
        searchRequests  = Counter.builder("search.requests.total")
            .description("Total number of search queries")
            .register(registry);

        searchErrors    = Counter.builder("search.errors.total")
            .description("Total number of failed search queries")
            .register(registry);

        searchLatency   = Timer.builder("search.latency")
            .description("Search query latency")
            .publishPercentiles(0.5, 0.95, 0.99)  // p50, p95, p99
            .register(registry);

        // Ingestion
        filesIndexed    = Counter.builder("ingestion.files.indexed.total")
            .description("Total files successfully indexed")
            .register(registry);

        filesDeleted    = Counter.builder("ingestion.files.deleted.total")
            .description("Total files removed from index")
            .register(registry);

        chunksCreated   = Counter.builder("ingestion.chunks.created.total")
            .description("Total chunks created across all indexed files")
            .register(registry);

        // Queue size — gauge (current value, not cumulative)
        registry.gauge("ingestion.queue.size", queueSize);

        // Embedding service
        embeddingRequests = Counter.builder("embedding.requests.total")
            .description("Total calls to the Python embedding service")
            .register(registry);

        embeddingErrors   = Counter.builder("embedding.errors.total")
            .description("Failed calls to the Python embedding service")
            .register(registry);

        embeddingLatency  = Timer.builder("embedding.latency")
            .description("Embedding service call latency")
            .publishPercentiles(0.5, 0.95, 0.99)
            .register(registry);
    }

    // ── Search ────────────────────────────────────────────────────────────────

    public void recordSearch(Duration latency) {
        searchRequests.increment();
        searchLatency.record(latency);
    }

    public void recordSearchError() {
        searchRequests.increment();
        searchErrors.increment();
    }

    // ── Ingestion ─────────────────────────────────────────────────────────────

    public void recordFileIndexed(int chunkCount) {
        filesIndexed.increment();
        chunksCreated.increment(chunkCount);
    }

    public void recordFileDeleted() {
        filesDeleted.increment();
    }

    public void setQueueSize(int size) {
        queueSize.set(size);
    }

    // ── Embedding ─────────────────────────────────────────────────────────────

    public void recordEmbeddingCall(Duration latency) {
        embeddingRequests.increment();
        embeddingLatency.record(latency);
    }

    public void recordEmbeddingError() {
        embeddingRequests.increment();
        embeddingErrors.increment();
    }
}
