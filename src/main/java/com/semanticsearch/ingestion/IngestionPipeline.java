package com.semanticsearch.ingestion;

import com.semanticsearch.embedding.EmbeddingClient;
import com.semanticsearch.model.Chunk;
import com.semanticsearch.model.FileEvent;
import com.semanticsearch.store.MetadataStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.sql.SQLException;
import java.time.Instant;
import java.util.List;

/**
 * Phase 2 update: wires EmbeddingClient into the ingestion pipeline.
 *
 * Flow is now:
 *   FileWatcher → Chunker → MetadataStore (SQLite) → EmbeddingClient (FAISS)
 *
 * EmbeddingClient is optional — if null, pipeline runs in Phase 1 mode
 * (chunk + persist only, no vectors). This makes the class backward-compatible
 * and easier to test without a running Python service.
 */
public class IngestionPipeline {

    private static final Logger log = LoggerFactory.getLogger(IngestionPipeline.class);

    private final DocumentChunker chunker;
    private final MetadataStore metadataStore;
    private final EmbeddingClient embeddingClient; // null = Phase 1 mode

    // Phase 1 constructor (no embedding)
    public IngestionPipeline(DocumentChunker chunker, MetadataStore metadataStore) {
        this(chunker, metadataStore, null);
    }

    // Phase 2 constructor (with embedding)
    public IngestionPipeline(DocumentChunker chunker, MetadataStore metadataStore,
                              EmbeddingClient embeddingClient) {
        this.chunker = chunker;
        this.metadataStore = metadataStore;
        this.embeddingClient = embeddingClient;
    }

    public void handle(FileEvent event) {
        log.info("Processing event: {} → {}", event.type(), event.filePath());
        switch (event.type()) {
            case CREATED, MODIFIED -> processFile(event.filePath());
            case DELETED           -> deleteFile(event.filePath());
        }
    }

    public void indexDirectory(Path dir) throws IOException {
        log.info("Starting bulk index of: {}", dir);

        // Sanity check: warn if embedding service is down before a long bulk run
        if (embeddingClient != null && !embeddingClient.isHealthy()) {
            log.warn("Embedding service unreachable at startup — vectors will NOT be indexed. " +
                     "Start the Python service and re-run to embed.");
        }

        int processed = 0;
        int skipped = 0;

        try (var stream = Files.walk(dir)) {
            for (Path path : (Iterable<Path>) stream::iterator) {
                if (!Files.isRegularFile(path)) continue;

                String filePath = path.toString();
                String lower = filePath.toLowerCase();
                if (!lower.endsWith(".txt") && !lower.endsWith(".md") && !lower.endsWith(".pdf")) continue;

                try {
                    Instant lastModified = Files.readAttributes(path, BasicFileAttributes.class)
                                               .lastModifiedTime().toInstant();

                    if (metadataStore.isFileUpToDate(filePath, lastModified)) {
                        log.debug("Skipping unchanged file: {}", filePath);
                        skipped++;
                        continue;
                    }

                    processFile(filePath);
                    processed++;

                } catch (Exception e) {
                    log.error("Failed to index file: {}", filePath, e);
                }
            }
        }

        log.info("Bulk index complete. Processed: {}, Skipped (unchanged): {}", processed, skipped);
        log.info("Total chunks in store: {}", getTotalChunks());
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    private void processFile(String filePath) {
        try {
            // Step 1: chunk
            List<Chunk> chunks = chunker.chunk(filePath);
            if (chunks.isEmpty()) {
                log.warn("No chunks produced for: {}", filePath);
                return;
            }

            // Step 2: persist to SQLite
            metadataStore.saveChunks(chunks);

            Instant lastModified = Files.getLastModifiedTime(Path.of(filePath)).toInstant();
            metadataStore.markFileIndexed(filePath, chunks.size(), lastModified);

            // Step 3: embed + store in FAISS (Phase 2)
            if (embeddingClient != null) {
                embeddingClient.embedChunks(chunks);
                // Mark each chunk as embedded in SQLite for tracking
                for (Chunk chunk : chunks) {
                    metadataStore.markChunkEmbedded(chunk.chunkId());
                }
            }

            log.info("Indexed {} → {} chunks{}", filePath, chunks.size(),
                embeddingClient != null ? " (embedded)" : " (no embedding)");

            // Phase 4 hook: tantivyIndexer.index(chunks)

        } catch (IOException e) {
            log.error("Failed to read/chunk file: {}", filePath, e);
        } catch (SQLException e) {
            log.error("Failed to persist chunks for: {}", filePath, e);
        }
    }

    private void deleteFile(String filePath) {
        try {
            // Delete from SQLite
            // Fetch chunk IDs first so we can delete vectors too
            if (embeddingClient != null) {
                var chunks = metadataStore.findByIds(
                    metadataStore.findUnembedded().stream() // reuse — find all for this file
                        .filter(c -> c.filePath().equals(filePath))
                        .map(c -> c.chunkId())
                        .toList()
                );
                for (var chunk : chunks) {
                    try {
                        embeddingClient.deleteVector(chunk.chunkId());
                    } catch (Exception e) {
                        log.warn("Failed to delete vector for {}: {}", chunk.chunkId(), e.getMessage());
                    }
                }
            }

            metadataStore.deleteChunksForFile(filePath);

        } catch (SQLException e) {
            log.error("Failed to delete chunks for: {}", filePath, e);
        }
    }

    private int getTotalChunks() {
        try {
            return metadataStore.getTotalChunkCount();
        } catch (SQLException e) {
            return -1;
        }
    }
}
