package com.semanticsearch;

import com.semanticsearch.model.Chunk;
import com.semanticsearch.store.MetadataStore;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.sql.SQLException;
import java.time.Instant;
import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.*;

class MetadataStoreTest {

    private MetadataStore store;

    @BeforeEach
    void setUp(@TempDir Path tempDir) throws SQLException {
        store = new MetadataStore(tempDir.resolve("test.db").toString());
    }

    @AfterEach
    void tearDown() throws SQLException {
        store.close();
    }

    @Test
    void savesAndRetrievesChunk() throws SQLException {
        Chunk chunk = testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "Hello world text");

        store.saveChunks(List.of(chunk));

        Optional<Chunk> found = store.findById("doc1_chunk_0");
        assertThat(found).isPresent();
        assertThat(found.get().text()).isEqualTo("Hello world text");
        assertThat(found.get().filePath()).isEqualTo("/docs/doc1.txt");
    }

    @Test
    void savesMultipleChunksAtomically() throws SQLException {
        List<Chunk> chunks = List.of(
            testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "First chunk"),
            testChunk("doc1_chunk_1", "/docs/doc1.txt", 1, "Second chunk"),
            testChunk("doc1_chunk_2", "/docs/doc1.txt", 2, "Third chunk")
        );

        store.saveChunks(chunks);

        assertThat(store.getTotalChunkCount()).isEqualTo(3);
    }

    @Test
    void batchFindByIdsReturnsAllMatching() throws SQLException {
        store.saveChunks(List.of(
            testChunk("a_chunk_0", "/a.txt", 0, "Alpha text"),
            testChunk("b_chunk_0", "/b.txt", 0, "Beta text"),
            testChunk("c_chunk_0", "/c.txt", 0, "Gamma text")
        ));

        List<Chunk> found = store.findByIds(List.of("a_chunk_0", "c_chunk_0"));

        assertThat(found).hasSize(2);
        assertThat(found).extracting(Chunk::chunkId)
                         .containsExactlyInAnyOrder("a_chunk_0", "c_chunk_0");
    }

    @Test
    void deletesChunksForFile() throws SQLException {
        store.saveChunks(List.of(
            testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "chunk 0"),
            testChunk("doc1_chunk_1", "/docs/doc1.txt", 1, "chunk 1"),
            testChunk("doc2_chunk_0", "/docs/doc2.txt", 0, "other file")
        ));

        store.deleteChunksForFile("/docs/doc1.txt");

        assertThat(store.getTotalChunkCount()).isEqualTo(1);
        assertThat(store.findById("doc1_chunk_0")).isEmpty();
        assertThat(store.findById("doc2_chunk_0")).isPresent();
    }

    @Test
    void tracksEmbeddingStatus() throws SQLException {
        store.saveChunks(List.of(
            testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "text"),
            testChunk("doc1_chunk_1", "/docs/doc1.txt", 1, "text")
        ));

        List<Chunk> unembedded = store.findUnembedded();
        assertThat(unembedded).hasSize(2);

        store.markChunkEmbedded("doc1_chunk_0");

        assertThat(store.findUnembedded()).hasSize(1);
        assertThat(store.findUnembedded().get(0).chunkId()).isEqualTo("doc1_chunk_1");
    }

    @Test
    void detectsUpToDateFiles() throws SQLException {
        Instant modifiedTime = Instant.now().minusSeconds(60);
        store.markFileIndexed("/docs/doc1.txt", 3, modifiedTime);

        // Same or older modification time → up to date
        assertThat(store.isFileUpToDate("/docs/doc1.txt", modifiedTime)).isTrue();

        // Newer modification time → needs re-indexing
        assertThat(store.isFileUpToDate("/docs/doc1.txt", Instant.now())).isFalse();

        // Unknown file → needs indexing
        assertThat(store.isFileUpToDate("/docs/unknown.txt", Instant.now())).isFalse();
    }

    @Test
    void upsertReplacesExistingChunk() throws SQLException {
        store.saveChunks(List.of(testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "original text")));
        store.saveChunks(List.of(testChunk("doc1_chunk_0", "/docs/doc1.txt", 0, "updated text")));

        Optional<Chunk> found = store.findById("doc1_chunk_0");
        assertThat(found.get().text()).isEqualTo("updated text");
        assertThat(store.getTotalChunkCount()).isEqualTo(1); // no duplicate
    }

    // -------------------------------------------------------------------------
    // Helper
    // -------------------------------------------------------------------------

    private Chunk testChunk(String id, String filePath, int index, String text) {
        return new Chunk(id, filePath, index, text, text.length() / 4, Instant.now());
    }
}
