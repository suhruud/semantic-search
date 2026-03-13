package com.semanticsearch.model;

import java.time.Instant;

/**
 * Represents a single chunk of text extracted from a document.
 *
 * chunk_id is the universal key that ties together:
 *   - MetadataStore (SQLite)
 *   - FAISS vector index      (Phase 2)
 *   - Tantivy BM25 index      (Phase 4)
 *
 * Format: "<sanitized_filename>_chunk_<index>"
 * Example: "distributed_systems_notes_chunk_3"
 */
public record Chunk(
    String chunkId,       // universal key across all indexes
    String filePath,      // absolute path of source file
    int chunkIndex,       // position within document (0-based)
    String text,          // raw chunk text
    int tokenCount,       // approximate token count
    Instant createdAt     // ingestion timestamp
) {
    /**
     * Builds a deterministic chunk_id from file path and chunk index.
     * Deterministic so re-indexing the same file produces the same IDs.
     */
    public static String buildChunkId(String filePath, int chunkIndex) {
        String filename = filePath.replaceAll(".*/", "")   // strip path
                                  .replaceAll("\\.[^.]+$", "") // strip extension
                                  .replaceAll("[^a-zA-Z0-9]", "_") // sanitize
                                  .toLowerCase();
        return filename + "_chunk_" + chunkIndex;
    }
}
