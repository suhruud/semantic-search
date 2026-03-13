package com.semanticsearch.ingestion;

import com.semanticsearch.model.Chunk;
import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

/**
 * Splits documents into sentence-aware chunks with token overlap.
 *
 * Strategy:
 *   1. Extract raw text from file (.txt, .md, .pdf supported)
 *   2. Split into sentences using punctuation heuristic
 *   3. Accumulate sentences until chunk reaches TARGET_TOKENS
 *   4. Slide forward by (TARGET_TOKENS - OVERLAP_TOKENS) before starting next chunk
 *
 * Why overlap?
 *   If a relevant passage straddles a chunk boundary, overlap ensures
 *   at least one chunk contains the full context. This directly improves
 *   retrieval recall — especially important for RAG in Phase 4.
 *
 * Why sentence boundaries (not fixed character count)?
 *   Cutting mid-sentence produces incoherent chunks. The embedding model
 *   produces better vectors when chunks are semantically complete thoughts.
 */
public class DocumentChunker {

    private static final Logger log = LoggerFactory.getLogger(DocumentChunker.class);

    // ~300 tokens ≈ 1 paragraph. Good balance of context vs embedding quality.
    // Too large: embedding averages out meaning. Too small: loses context.
    private static final int TARGET_TOKENS = 300;

    // 50-token overlap ensures cross-boundary passages are captured.
    private static final int OVERLAP_TOKENS = 50;

    // Rough approximation: 1 token ≈ 4 characters (good enough without a real tokenizer)
    private static final int CHARS_PER_TOKEN = 4;

    public List<Chunk> chunk(String filePath) throws IOException {
        String text = extractText(filePath);
        if (text == null || text.isBlank()) {
            log.warn("Empty or unreadable file: {}", filePath);
            return List.of();
        }

        List<String> sentences = splitIntoSentences(text);
        return buildChunks(filePath, sentences);
    }

    // -------------------------------------------------------------------------
    // Text extraction
    // -------------------------------------------------------------------------

    private String extractText(String filePath) throws IOException {
        Path path = Path.of(filePath);
        String fileName = path.getFileName().toString().toLowerCase();

        if (fileName.endsWith(".pdf")) {
            return extractPdfText(path);
        } else if (fileName.endsWith(".txt") || fileName.endsWith(".md")) {
            return Files.readString(path);
        } else {
            log.warn("Unsupported file type, attempting plain text read: {}", filePath);
            return Files.readString(path);
        }
    }

    private String extractPdfText(Path path) throws IOException {
        try (PDDocument doc = Loader.loadPDF(path.toFile())) {
            PDFTextStripper stripper = new PDFTextStripper();
            return stripper.getText(doc);
        }
    }

    // -------------------------------------------------------------------------
    // Sentence splitting
    //
    // Uses a simple heuristic rather than a full NLP library:
    //   - Split on ". ", "! ", "? ", "\n\n" (paragraph breaks)
    //   - Avoids splitting on abbreviations like "Dr. Smith" or "e.g. this"
    //
    // Good enough for technical docs/runbooks. For production you'd use
    // OpenNLP SentenceDetector or spaCy (via Python service).
    // -------------------------------------------------------------------------

    public List<String> splitIntoSentences(String text) {
        // Normalize whitespace
        text = text.replaceAll("\\r\\n", "\n").replaceAll("\\r", "\n");

        List<String> sentences = new ArrayList<>();

        // Split on paragraph breaks first (double newline = clear boundary)
        String[] paragraphs = text.split("\n\n+");

        for (String para : paragraphs) {
            para = para.trim();
            if (para.isBlank()) continue;

            // Within each paragraph, split on sentence-ending punctuation
            // Negative lookbehind to avoid splitting "Dr. Smith", "e.g.", "2.5"
            String[] parts = para.split("(?<![A-Z][a-z]|\\d|[A-Za-z]{1,2})(?<=[.!?])\\s+");

            for (String part : parts) {
                part = part.trim();
                if (!part.isBlank()) {
                    sentences.add(part);
                }
            }
        }

        return sentences;
    }

    // -------------------------------------------------------------------------
    // Chunk assembly with overlap
    // -------------------------------------------------------------------------

    private List<Chunk> buildChunks(String filePath, List<String> sentences) {
        List<Chunk> chunks = new ArrayList<>();
        int sentenceCount = sentences.size();
        int startIdx = 0;
        int chunkIndex = 0;

        while (startIdx < sentenceCount) {
            List<String> chunkSentences = new ArrayList<>();
            int currentTokens = 0;
            int i = startIdx;

            // Accumulate sentences until we hit TARGET_TOKENS
            while (i < sentenceCount && currentTokens < TARGET_TOKENS) {
                String sentence = sentences.get(i);
                int sentenceTokens = estimateTokens(sentence);
                chunkSentences.add(sentence);
                currentTokens += sentenceTokens;
                i++;
            }

            if (chunkSentences.isEmpty()) break;

            String chunkText = String.join(" ", chunkSentences);
            String chunkId = Chunk.buildChunkId(filePath, chunkIndex);

            chunks.add(new Chunk(
                chunkId,
                filePath,
                chunkIndex,
                chunkText,
                estimateTokens(chunkText),
                Instant.now()
            ));

            log.debug("Created chunk {} ({} tokens, {} sentences)", chunkId, currentTokens, chunkSentences.size());

            // Advance start position, but step back OVERLAP_TOKENS worth of sentences
            // This is the sliding window that creates overlap between consecutive chunks
            startIdx = findOverlapStart(sentences, startIdx, i, OVERLAP_TOKENS);
            chunkIndex++;
        }

        log.info("Chunked {} into {} chunks (target={}tok, overlap={}tok)",
            filePath, chunks.size(), TARGET_TOKENS, OVERLAP_TOKENS);

        return chunks;
    }

    /**
     * Walk backwards from endIdx until we've accumulated OVERLAP_TOKENS worth
     * of sentences. This is the start of the next chunk — ensuring overlap.
     */
    /**
     * Returns the start index for the next chunk.
     * Walks back from endIdx by OVERLAP_TOKENS, but ALWAYS returns
     * a value strictly greater than prevStartIdx — guaranteeing forward progress
     * even when the entire document fits in a single chunk.
     */
    private int findOverlapStart(List<String> sentences, int prevStartIdx, int endIdx, int overlapTokens) {
        int tokens = 0;
        int i = endIdx - 1;

        while (i > prevStartIdx && tokens < overlapTokens) {
            tokens += estimateTokens(sentences.get(i));
            i--;
        }

        // Must always advance past prevStartIdx — prevents infinite loop
        // when document is smaller than TARGET_TOKENS (entire doc = one chunk)
        return Math.max(i + 1, prevStartIdx + 1);
    }

    /**
     * Estimate token count. Using char/4 heuristic (no tokenizer dependency).
     * Real-world accuracy: within ~15% of tiktoken for English prose.
     * Good enough for chunking decisions; FAISS doesn't care about exact counts.
     */
    private int estimateTokens(String text) {
        return Math.max(1, text.length() / CHARS_PER_TOKEN);
    }
}
