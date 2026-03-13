package com.semanticsearch;

import com.semanticsearch.embedding.EmbeddingClient;
import com.semanticsearch.ingestion.DocumentChunker;
import com.semanticsearch.ingestion.FileWatcher;
import com.semanticsearch.ingestion.IngestionPipeline;
import com.semanticsearch.ingestion.IngestionQueue;
import com.semanticsearch.store.MetadataStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.SQLException;
import org.springframework.boot.web.embedded.tomcat.TomcatServletWebServerFactory;
import org.springframework.boot.web.server.WebServerFactoryCustomizer;

/**
 * Phase 5 — Spring Boot entrypoint.
 *
 * Startup sequence:
 *   1. Spring wires all beans (EmbeddingClient, MetadataStore, etc.)
 *   2. IngestionPipeline bulk-indexes the docs directory
 *   3. FileWatcher starts watching for changes → events go to IngestionQueue
 *   4. Spring Boot starts HTTP server on port 8080
 *
 * Endpoints available after startup:
 *   POST http://localhost:8080/api/search
 *   GET  http://localhost:8080/api/ask?question=...
 *   GET  http://localhost:8080/api/stats
 *   GET  http://localhost:8080/actuator/health
 *   GET  http://localhost:8080/actuator/prometheus   ← metrics for Prometheus/Grafana
 */
@SpringBootApplication
public class Main {

    private static final Logger log = LoggerFactory.getLogger(Main.class);

    public static void main(String[] args) {
        SpringApplication.run(Main.class, args);
    }

    @Bean
    public MetadataStore metadataStore(@Value("${app.db-path:./search.db}") String dbPath)
            throws SQLException {
        return new MetadataStore(dbPath);
    }

    @Bean
    public DocumentChunker documentChunker() {
        return new DocumentChunker();
    }

    @Bean
    public IngestionPipeline ingestionPipeline(
            DocumentChunker chunker,
            MetadataStore metadataStore,
            EmbeddingClient embeddingClient,
            @Value("${app.docs-dir:./docs}") String docsDir
    ) throws IOException {
        IngestionPipeline pipeline = new IngestionPipeline(chunker, metadataStore, embeddingClient);

        // Bulk index on startup
        Path dir = Path.of(docsDir);
        if (!Files.exists(dir)) {
            Files.createDirectories(dir);
            log.info("Created docs directory: {}", dir.toAbsolutePath());
        }
        pipeline.indexDirectory(dir);

        return pipeline;
    }

    @Bean("docsFileWatcher")
    public FileWatcher fileWatcher(
            IngestionQueue queue,
            IngestionPipeline pipeline,
            @Value("${app.docs-dir:./docs}") String docsDir,
            @Value("${app.watch-enabled:true}") boolean watchEnabled
    ) throws IOException {
        queue.setPipeline(pipeline);

        if (!watchEnabled) {
            log.info("File watching disabled via app.watch-enabled=false");
            return null;
        }

        Path dir = Path.of(docsDir);
        // FileWatcher emits to queue (async) not directly to pipeline (sync)
        FileWatcher watcher = new FileWatcher(dir, queue::submit);
        watcher.start();
        log.info("FileWatcher started on: {}", dir.toAbsolutePath());
        return watcher;
    }

    @Bean
    public WebServerFactoryCustomizer<TomcatServletWebServerFactory> tomcatCustomizer() {
        return factory -> factory.addConnectorCustomizers(connector -> {
            connector.setAsyncTimeout(180000);
        });
    }
}
