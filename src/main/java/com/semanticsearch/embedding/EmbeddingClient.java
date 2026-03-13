package com.semanticsearch.embedding;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.semanticsearch.model.Chunk;
import com.semanticsearch.metrics.SearchMetrics;
import okhttp3.*;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

/**
 * Phase 5 update:
 *   - Now a Spring @Component (injected via constructor)
 *   - Added getStats() for /api/stats endpoint
 *   - Added askStream() for SSE proxying through Java
 *   - Metrics wired in for embedding call latency tracking
 */
@Component
public class EmbeddingClient {

    private static final Logger log = LoggerFactory.getLogger(EmbeddingClient.class);
    private static final MediaType JSON = MediaType.get("application/json; charset=utf-8");
    private static final int MAX_BATCH_SIZE = 64;

    private final String baseUrl;
    private final OkHttpClient http;           // for regular requests
    private final OkHttpClient streamingHttp;  // for SSE streaming (no read timeout)
    private final ObjectMapper mapper;
    private final SearchMetrics metrics;

    public EmbeddingClient(
            @Value("${app.embedding-service-url:http://localhost:8000}") String baseUrl,
            SearchMetrics metrics
    ) {
        this.baseUrl = baseUrl.replaceAll("/$", "");
        this.metrics = metrics;
        this.mapper  = new ObjectMapper();
        this.http    = new OkHttpClient.Builder()
                .connectTimeout(10, TimeUnit.SECONDS)
                .readTimeout(120, TimeUnit.SECONDS)
                .writeTimeout(10, TimeUnit.SECONDS)
                .build();
        // Streaming client: no read timeout — SSE connection stays open until LLM finishes
        this.streamingHttp = new OkHttpClient.Builder()
                .connectTimeout(10, TimeUnit.SECONDS)
                .readTimeout(0, TimeUnit.SECONDS)
                .writeTimeout(10, TimeUnit.SECONDS)
                .build();
    }

    // -------------------------------------------------------------------------
    // Embed chunks
    // -------------------------------------------------------------------------

    public void embedChunks(List<Chunk> chunks) throws IOException {
        if (chunks.isEmpty()) return;

        for (int i = 0; i < chunks.size(); i += MAX_BATCH_SIZE) {
            List<Chunk> batch = chunks.subList(i, Math.min(i + MAX_BATCH_SIZE, chunks.size()));

            List<Map<String, String>> payload = batch.stream()
                    .map(c -> Map.of("chunk_id", c.chunkId(), "text", c.text()))
                    .toList();

            String json = mapper.writeValueAsString(Map.of("chunks", payload, "save", true));

            Instant t0 = Instant.now();
            try {
                Request request = new Request.Builder()
                        .url(baseUrl + "/embed")
                        .post(RequestBody.create(json, JSON))
                        .build();

                try (Response response = http.newCall(request).execute()) {
                    if (!response.isSuccessful())
                        throw new IOException("Embed failed: HTTP " + response.code());
                    metrics.recordEmbeddingCall(Duration.between(t0, Instant.now()));
                }
            } catch (IOException e) {
                metrics.recordEmbeddingError();
                throw e;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Vector search
    // -------------------------------------------------------------------------

    public List<Map<String, Object>> search(String query, int topK) throws IOException {
        String json = mapper.writeValueAsString(Map.of("query", query, "top_k", topK));

        Request request = new Request.Builder()
                .url(baseUrl + "/search")
                .post(RequestBody.create(json, JSON))
                .build();

        try (Response response = http.newCall(request).execute()) {
            if (!response.isSuccessful())
                throw new IOException("Search failed: HTTP " + response.code());
            Map<?, ?> result = mapper.readValue(response.body().string(), Map.class);
            return (List<Map<String, Object>>) result.get("results");
        }
    }

    // -------------------------------------------------------------------------
    // RAG streaming — proxies SSE from Python to the caller
    // -------------------------------------------------------------------------

    /**
     * Calls Python /ask and passes each SSE event to the consumer.
     * Consumer receives raw JSON strings like:
     *   {"type":"token","text":"The"}
     *   {"type":"done","sources":[...],"total_ms":4200}
     */
    public void askStream(String question, Consumer<String> eventConsumer) throws IOException {
        String json = mapper.writeValueAsString(Map.of("question", question));
        String url  = baseUrl + "/ask";

        log.info("askStream → calling Python: POST {}", url);
        log.info("askStream → payload: {}", json);

        Request request = new Request.Builder()
                .url(url)
                .post(RequestBody.create(json, JSON))
                .build();

        log.info("askStream → executing HTTP call...");
        try (Response response = streamingHttp.newCall(request).execute()) {
            log.info("askStream → got HTTP {}", response.code());
            if (!response.isSuccessful())
                throw new IOException("Ask failed: HTTP " + response.code());

            try (java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.InputStreamReader(response.body().byteStream()))) {
                String line;
                int lineCount = 0;
                while ((line = reader.readLine()) != null) {
                    lineCount++;
                    if (line.startsWith("data: ")) {
                        String data = line.substring(6).trim();
                        if (!data.isEmpty()) {
                            if (lineCount <= 3) log.info("askStream → forwarding: {}", data);
                            eventConsumer.accept(data);
                        }
                    }
                }
                log.info("askStream → stream ended, total lines: {}", lineCount);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Delete vector
    // -------------------------------------------------------------------------

    public void deleteVector(String chunkId) throws IOException {
        Request request = new Request.Builder()
                .url(baseUrl + "/vectors/" + chunkId)
                .delete()
                .build();
        try (Response response = http.newCall(request).execute()) {
            if (response.code() != 404 && !response.isSuccessful())
                throw new IOException("Delete failed: HTTP " + response.code());
        }
    }

    // -------------------------------------------------------------------------
    // Stats + health
    // -------------------------------------------------------------------------

    public Map<String, Object> getStats() throws IOException {
        Request request = new Request.Builder()
                .url(baseUrl + "/stats")
                .get()
                .build();
        try (Response response = http.newCall(request).execute()) {
            if (!response.isSuccessful())
                throw new IOException("Stats failed: HTTP " + response.code());
            return mapper.readValue(response.body().string(), Map.class);
        }
    }

    public boolean isHealthy() {
        try {
            Request request = new Request.Builder()
                    .url(baseUrl + "/health").get().build();
            try (Response response = http.newCall(request).execute()) {
                return response.isSuccessful();
            }
        } catch (IOException e) {
            return false;
        }
    }
}