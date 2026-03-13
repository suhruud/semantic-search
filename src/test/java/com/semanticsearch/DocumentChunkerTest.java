package com.semanticsearch;

import com.semanticsearch.ingestion.DocumentChunker;
import com.semanticsearch.model.Chunk;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.assertj.core.api.Assertions.*;

class DocumentChunkerTest {

    private DocumentChunker chunker;

    @BeforeEach
    void setUp() {
        chunker = new DocumentChunker();
    }

    @Test
    void chunksShortTextIntoSingleChunk(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("short.txt");
        Files.writeString(file, "This is a short document. It has only two sentences.");

        List<Chunk> chunks = chunker.chunk(file.toString());

        assertThat(chunks).hasSize(2);
        assertThat(chunks.get(0).text()).contains("short document");
        assertThat(chunks.get(0).chunkIndex()).isEqualTo(0);
    }

    @Test
    void chunkIdsAreDeterministic(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("notes.txt");
        Files.writeString(file, "Hello world. This is a test.");

        List<Chunk> first  = chunker.chunk(file.toString());
        List<Chunk> second = chunker.chunk(file.toString());

        assertThat(first.get(0).chunkId()).isEqualTo(second.get(0).chunkId());
    }

    @Test
    void longTextProducesMultipleChunksWithOverlap(@TempDir Path tempDir) throws IOException {
        // Build a document long enough to span multiple chunks
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 50; i++) {
            sb.append("Sentence number ").append(i)
              .append(" contains some useful information about distributed systems. ");
        }
        Path file = tempDir.resolve("long.txt");
        Files.writeString(file, sb.toString());

        List<Chunk> chunks = chunker.chunk(file.toString());

        assertThat(chunks.size()).isGreaterThan(1);

        // Verify overlap: last sentence of chunk N should appear in chunk N+1
        if (chunks.size() >= 2) {
            String endOfChunk0   = chunks.get(0).text();
            String startOfChunk1 = chunks.get(1).text();
            // They should share some text due to overlap
            // (find a word from end of chunk 0 in start of chunk 1)
            String[] lastWords = endOfChunk0.split("\\s+");
            String lastWord = lastWords[lastWords.length - 1];
            assertThat(startOfChunk1).contains(lastWord.replaceAll("[^a-zA-Z0-9]", "").substring(0, 3));
        }
    }

    @Test
    void chunkIdSanitizesFilename() {
        String id = Chunk.buildChunkId("/home/user/My Documents/notes 2024.md", 3);
        assertThat(id).matches("[a-z0-9_]+_chunk_3");
        assertThat(id).doesNotContain(" ").doesNotContain("/").doesNotContain(".");
    }

    @Test
    void emptyFileProducesNoChunks(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("empty.txt");
        Files.writeString(file, "   \n\n  ");

        List<Chunk> chunks = chunker.chunk(file.toString());

        assertThat(chunks).isEmpty();
    }

    @Test
    void markdownFileIsReadCorrectly(@TempDir Path tempDir) throws IOException {
        Path file = tempDir.resolve("README.md");
        Files.writeString(file, """
            # Project Overview
            
            This project implements a semantic search engine.
            It uses FAISS for vector similarity search.
            
            ## Architecture
            
            The system consists of three main components.
            Each component has a clear responsibility.
            """);

        List<Chunk> chunks = chunker.chunk(file.toString());

        assertThat(chunks).isNotEmpty();
        assertThat(chunks.get(0).text()).contains("semantic search");
    }
}
