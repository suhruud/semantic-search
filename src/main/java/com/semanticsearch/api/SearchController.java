package com.semanticsearch.api;

import com.semanticsearch.embedding.EmbeddingClient;
import com.semanticsearch.metrics.SearchMetrics;
import com.semanticsearch.model.Chunk;
import com.semanticsearch.store.MetadataStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

@RestController
@RequestMapping("/api")
public class SearchController {

    private static final Logger log = LoggerFactory.getLogger(SearchController.class);

    private static final Set<String> ALLOWED_EXTENSIONS = Set.of(".txt", ".md");

    private final EmbeddingClient embeddingClient;
    private final MetadataStore metadataStore;
    private final SearchMetrics metrics;
    private final Path docsDir;

    private final ExecutorService sseExecutor = Executors.newCachedThreadPool(r -> {
        Thread t = new Thread(r, "sse-worker");
        t.setDaemon(true);
        return t;
    });

    public SearchController(EmbeddingClient embeddingClient,
                            MetadataStore metadataStore,
                            SearchMetrics metrics,
                            @Value("${app.docs-dir:./docs}") String docsDir) {
        this.embeddingClient = embeddingClient;
        this.metadataStore   = metadataStore;
        this.metrics         = metrics;
        this.docsDir         = Path.of(docsDir);
    }

    // ── POST /api/search ──────────────────────────────────────────────────────

    @PostMapping("/search")
    public Map<String, Object> search(@RequestBody SearchRequest req) {
        Instant start = Instant.now();
        try {
            List<Map<String, Object>> vectorResults = embeddingClient.search(
                    req.query(), req.topK() > 0 ? req.topK() : 5);

            List<String> chunkIds = vectorResults.stream()
                    .map(r -> (String) r.get("chunk_id"))
                    .toList();

            List<Chunk> chunks = metadataStore.findByIds(chunkIds);
            Map<String, Chunk> chunkMap = new java.util.HashMap<>();
            chunks.forEach(c -> chunkMap.put(c.chunkId(), c));

            List<Map<String, Object>> enriched = vectorResults.stream()
                    .filter(r -> chunkMap.containsKey(r.get("chunk_id")))
                    .map(r -> {
                        String cid  = (String) r.get("chunk_id");
                        Chunk chunk = chunkMap.get(cid);
                        return (Map<String, Object>) Map.of(
                                "chunkId",  cid,
                                "text",     chunk.text(),
                                "filePath", chunk.filePath(),
                                "score",    r.get("score")
                        );
                    })
                    .toList();

            Duration latency = Duration.between(start, Instant.now());
            metrics.recordSearch(latency);
            return Map.of("results", enriched, "queryTimeMs", latency.toMillis());

        } catch (Exception e) {
            metrics.recordSearchError();
            log.error("Search failed: {}", e.getMessage(), e);
            throw new RuntimeException("Search failed: " + e.getMessage());
        }
    }

    // ── GET /api/ask (SSE) ────────────────────────────────────────────────────

    @GetMapping(value = "/ask", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter ask(@RequestParam String question) {
        // Long timeout — Ollama generation on first call can take 20-30 seconds
        SseEmitter emitter = new SseEmitter(180_000L);

        sseExecutor.submit(() -> {
            log.info("SSE ask started: {}", question);
            try {
                embeddingClient.askStream(question, rawJson -> {
                    try {
//                        emitter.send(SseEmitter.event().data(rawJson));
                        emitter.send(SseEmitter.event()
                                .data(rawJson)
                                .reconnectTime(0));
                    } catch (IOException e) {
                        log.warn("SSE send failed (client disconnected?): {}", e.getMessage());
                        emitter.completeWithError(e);
                    }
                });
                log.info("SSE ask completed: {}", question);
                emitter.complete();
            } catch (Exception e) {
                log.error("SSE ask failed: {}", e.getMessage(), e);
                try {
                    emitter.send(SseEmitter.event().data(
                            "{\"type\":\"error\",\"message\":\"" + e.getMessage() + "\"}"));
                } catch (IOException ignored) {}
                emitter.completeWithError(e);
            }
        });

        return emitter;
    }

    // ── GET /api/stats ────────────────────────────────────────────────────────

    @GetMapping("/stats")
    public Map<String, Object> stats() {
        try {
            int totalChunks = metadataStore.getTotalChunkCount();
            Map<String, Object> embeddingStats = embeddingClient.getStats();
            return Map.of(
                    "totalChunks",  totalChunks,
                    "totalVectors", embeddingStats.getOrDefault("total_vectors", 0),
                    "device",       embeddingStats.getOrDefault("device", "unknown"),
                    "status",       "ok"
            );
        } catch (Exception e) {
            return Map.of("status", "degraded", "error", e.getMessage());
        }
    }

    // ── POST /api/upload ──────────────────────────────────────────────────────

    @PostMapping("/upload")
    public Map<String, Object> upload(@RequestParam("file") MultipartFile file) throws Exception {
        String originalName = file.getOriginalFilename();
        if (originalName == null || originalName.isBlank())
            throw new IllegalArgumentException("Missing filename");

        String lower = originalName.toLowerCase();
        boolean allowed = ALLOWED_EXTENSIONS.stream().anyMatch(lower::endsWith);
        if (!allowed)
            throw new IllegalArgumentException("Unsupported file type. Allowed: .txt, .md");

        Files.createDirectories(docsDir);
        Path dest = docsDir.resolve(originalName);
        file.transferTo(dest);
        // FileWatcher picks up the new file automatically — no need to call pipeline directly
        log.info("Uploaded: {} — queued for indexing via FileWatcher", originalName);
        return Map.of("filename", originalName, "status", "indexed");
    }

    record SearchRequest(String query, int topK) {}
}