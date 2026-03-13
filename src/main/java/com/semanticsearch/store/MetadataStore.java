package com.semanticsearch.store;

import com.semanticsearch.model.Chunk;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.sql.*;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * Persists chunk metadata to SQLite.
 *
 * Why SQLite here (not Postgres/MySQL)?
 *   - Zero setup: single file, no server process
 *   - Perfect for a local personal project
 *   - Easy to inspect with any SQLite browser
 *   - Swappable to Postgres later with minimal changes (just change the JDBC URL)
 *
 * Role in the system:
 *   FAISS stores vectors indexed by a numeric ID.
 *   Tantivy stores text indexed by chunk_id.
 *   This store is the source of truth for chunk_id → full text + file metadata.
 *   After search, both FAISS and Tantivy return chunk_ids — this store
 *   resolves them back to the actual text to show the user (or feed to LLM).
 *
 * Thread safety:
 *   SQLite in WAL mode supports concurrent reads and one write at a time.
 *   Uses a single connection per instance — fine for Phase 1.
 *   Phase 5 (production hardening) can switch to a connection pool (HikariCP).
 */
public class MetadataStore implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(MetadataStore.class);

    private static final String CREATE_CHUNKS_TABLE = """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id      TEXT PRIMARY KEY,
            file_path     TEXT NOT NULL,
            chunk_index   INTEGER NOT NULL,
            text          TEXT NOT NULL,
            token_count   INTEGER NOT NULL,
            created_at    TEXT NOT NULL,
            embedded_at   TEXT,           -- null until Phase 2 embedding is complete
            indexed_at    TEXT            -- null until Phase 4 Tantivy indexing is done
        )
        """;

    private static final String CREATE_FILES_TABLE = """
        CREATE TABLE IF NOT EXISTS indexed_files (
            file_path     TEXT PRIMARY KEY,
            last_modified TEXT NOT NULL,
            chunk_count   INTEGER NOT NULL,
            indexed_at    TEXT NOT NULL
        )
        """;

    private static final String CREATE_CHUNK_IDX = """
        CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path)
        """;

    private final Connection conn;

    public MetadataStore(String dbPath) throws SQLException {
        // sqlite-jdbc driver
        this.conn = DriverManager.getConnection("jdbc:sqlite:" + dbPath);

        // WAL mode: allows reads during writes (better for future concurrency)
        try (Statement st = conn.createStatement()) {
            st.execute("PRAGMA journal_mode=WAL");
            st.execute("PRAGMA synchronous=NORMAL"); // faster writes, safe with WAL
        }

        initSchema();
        log.info("MetadataStore initialized at {}", dbPath);
    }

    private void initSchema() throws SQLException {
        try (Statement st = conn.createStatement()) {
            st.execute(CREATE_CHUNKS_TABLE);
            st.execute(CREATE_FILES_TABLE);
            st.execute(CREATE_CHUNK_IDX);
        }
    }

    // -------------------------------------------------------------------------
    // Write operations
    // -------------------------------------------------------------------------

    /**
     * Inserts all chunks for a file atomically.
     * Uses a transaction: either all chunks are saved or none (no partial state).
     */
    public void saveChunks(List<Chunk> chunks) throws SQLException {
        if (chunks.isEmpty()) return;

        String sql = """
            INSERT OR REPLACE INTO chunks
                (chunk_id, file_path, chunk_index, text, token_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """;

        conn.setAutoCommit(false);
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            for (Chunk chunk : chunks) {
                ps.setString(1, chunk.chunkId());
                ps.setString(2, chunk.filePath());
                ps.setInt(3, chunk.chunkIndex());
                ps.setString(4, chunk.text());
                ps.setInt(5, chunk.tokenCount());
                ps.setString(6, chunk.createdAt().toString());
                ps.addBatch();
            }
            ps.executeBatch();
            conn.commit();
            log.info("Saved {} chunks for {}", chunks.size(), chunks.get(0).filePath());
        } catch (SQLException e) {
            conn.rollback();
            throw e;
        } finally {
            conn.setAutoCommit(true);
        }
    }

    /**
     * Records a file as indexed. Used to avoid re-processing unchanged files.
     */
    public void markFileIndexed(String filePath, int chunkCount, Instant lastModified) throws SQLException {
        String sql = """
            INSERT OR REPLACE INTO indexed_files (file_path, last_modified, chunk_count, indexed_at)
            VALUES (?, ?, ?, ?)
            """;
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, filePath);
            ps.setString(2, lastModified.toString());
            ps.setInt(3, chunkCount);
            ps.setString(4, Instant.now().toString());
            ps.executeUpdate();
        }
    }

    /**
     * Called in Phase 2 after a chunk's embedding is stored in FAISS.
     * Tracks which chunks still need embedding (useful for incremental updates).
     */
    public void markChunkEmbedded(String chunkId) throws SQLException {
        String sql = "UPDATE chunks SET embedded_at = ? WHERE chunk_id = ?";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, Instant.now().toString());
            ps.setString(2, chunkId);
            ps.executeUpdate();
        }
    }

    /**
     * Deletes all chunks for a file. Called when FileWatcher detects a deletion.
     */
    public void deleteChunksForFile(String filePath) throws SQLException {
        String sql = "DELETE FROM chunks WHERE file_path = ?";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, filePath);
            int deleted = ps.executeUpdate();
            log.info("Deleted {} chunks for removed file: {}", deleted, filePath);
        }
    }

    // -------------------------------------------------------------------------
    // Read operations
    // -------------------------------------------------------------------------

    /**
     * Resolves a chunk_id to its full text. Called after search to retrieve
     * the actual content to display (or pass to LLM in Phase 4).
     */
    public Optional<Chunk> findById(String chunkId) throws SQLException {
        String sql = "SELECT * FROM chunks WHERE chunk_id = ?";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, chunkId);
            ResultSet rs = ps.executeQuery();
            if (rs.next()) {
                return Optional.of(mapRow(rs));
            }
        }
        return Optional.empty();
    }

    /**
     * Batch lookup — used after search when we have a list of chunk_ids
     * and need to fetch all their texts in one query.
     */
    public List<Chunk> findByIds(List<String> chunkIds) throws SQLException {
        if (chunkIds.isEmpty()) return List.of();

        String placeholders = "?,".repeat(chunkIds.size());
        placeholders = placeholders.substring(0, placeholders.length() - 1);

        String sql = "SELECT * FROM chunks WHERE chunk_id IN (" + placeholders + ")";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            for (int i = 0; i < chunkIds.size(); i++) {
                ps.setString(i + 1, chunkIds.get(i));
            }
            ResultSet rs = ps.executeQuery();
            List<Chunk> result = new ArrayList<>();
            while (rs.next()) {
                result.add(mapRow(rs));
            }
            return result;
        }
    }

    /**
     * Returns all chunks not yet embedded. Used in Phase 2 to find
     * what still needs to be sent to the embedding service.
     */
    public List<Chunk> findUnembedded() throws SQLException {
        String sql = "SELECT * FROM chunks WHERE embedded_at IS NULL ORDER BY file_path, chunk_index";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ResultSet rs = ps.executeQuery();
            List<Chunk> result = new ArrayList<>();
            while (rs.next()) {
                result.add(mapRow(rs));
            }
            return result;
        }
    }

    /**
     * Checks if a file has been indexed and whether it has changed since.
     * Key for incremental indexing: don't re-process files that haven't changed.
     */
    public boolean isFileUpToDate(String filePath, Instant currentLastModified) throws SQLException {
        String sql = "SELECT last_modified FROM indexed_files WHERE file_path = ?";
        try (PreparedStatement ps = conn.prepareStatement(sql)) {
            ps.setString(1, filePath);
            ResultSet rs = ps.executeQuery();
            if (rs.next()) {
                Instant storedModified = Instant.parse(rs.getString("last_modified"));
                return !currentLastModified.isAfter(storedModified);
            }
        }
        return false; // not indexed yet
    }

    public int getTotalChunkCount() throws SQLException {
        try (Statement st = conn.createStatement()) {
            ResultSet rs = st.executeQuery("SELECT COUNT(*) FROM chunks");
            return rs.next() ? rs.getInt(1) : 0;
        }
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private Chunk mapRow(ResultSet rs) throws SQLException {
        return new Chunk(
            rs.getString("chunk_id"),
            rs.getString("file_path"),
            rs.getInt("chunk_index"),
            rs.getString("text"),
            rs.getInt("token_count"),
            Instant.parse(rs.getString("created_at"))
        );
    }

    @Override
    public void close() throws SQLException {
        if (conn != null && !conn.isClosed()) {
            conn.close();
        }
    }
}
