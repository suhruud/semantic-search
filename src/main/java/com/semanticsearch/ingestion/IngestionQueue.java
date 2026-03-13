package com.semanticsearch.ingestion;

import com.semanticsearch.metrics.SearchMetrics;
import com.semanticsearch.model.FileEvent;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import java.util.concurrent.*;

/**
 * Async bounded queue that decouples FileWatcher (producer) from
 * IngestionPipeline (consumer).
 *
 * Why this matters:
 *   Without a queue, a burst of file events (e.g., copying 100 docs at once)
 *   would spawn 100 parallel embedding calls, overwhelming the Python service.
 *   The queue absorbs the burst and processes events at a controlled rate.
 *
 * Design:
 *   - LinkedBlockingQueue with a capacity bound (default 500)
 *   - Fixed thread pool with configurable worker count (default 2)
 *   - Workers drain the queue and call IngestionPipeline.handle()
 *   - If queue is full, new events are DROPPED with a warning
 *     (better than blocking the FileWatcher thread or OOM)
 *
 * This is the producer-consumer pattern — comes up constantly in
 * system design interviews (Kafka, SQS, async job processors all use it).
 *
 * Metrics: queue depth is reported to Micrometer every second.
 */
@Component
public class IngestionQueue {

    private static final Logger log = LoggerFactory.getLogger(IngestionQueue.class);

    private final BlockingQueue<FileEvent> queue;
    private final ExecutorService workers;
    private final SearchMetrics metrics;
    private final ScheduledExecutorService metricsReporter;

    // IngestionPipeline is set via setter to avoid circular Spring dependency
    private volatile IngestionPipeline pipeline;

    public IngestionQueue(
        @Value("${app.ingestion.queue-capacity:500}") int capacity,
        @Value("${app.ingestion.worker-threads:2}") int workerThreads,
        SearchMetrics metrics
    ) {
        this.queue   = new LinkedBlockingQueue<>(capacity);
        this.workers = Executors.newFixedThreadPool(workerThreads,
            r -> { Thread t = new Thread(r, "ingestion-worker"); t.setDaemon(true); return t; });
        this.metrics = metrics;
        this.metricsReporter = Executors.newSingleThreadScheduledExecutor(
            r -> { Thread t = new Thread(r, "metrics-reporter"); t.setDaemon(true); return t; });
    }

    @PostConstruct
    public void start() {
        int workerCount = ((ThreadPoolExecutor) workers).getCorePoolSize();
        for (int i = 0; i < workerCount; i++) {
            workers.submit(this::drainLoop);
        }
        // Report queue depth every second
        metricsReporter.scheduleAtFixedRate(
            () -> metrics.setQueueSize(queue.size()), 0, 1, TimeUnit.SECONDS);
        log.info("IngestionQueue started — capacity={}, workers={}", queue.remainingCapacity(), workerCount);
    }

    @PreDestroy
    public void stop() {
        workers.shutdownNow();
        metricsReporter.shutdownNow();
        log.info("IngestionQueue stopped. Remaining events in queue: {}", queue.size());
    }

    public void setPipeline(IngestionPipeline pipeline) {
        this.pipeline = pipeline;
    }

    /**
     * Called by FileWatcher on the watcher thread.
     * Non-blocking — drops event if queue is full rather than blocking.
     */
    public void submit(FileEvent event) {
        boolean accepted = queue.offer(event);
        if (!accepted) {
            log.warn("Ingestion queue full (capacity={}), dropping event: {} {}",
                queue.size(), event.type(), event.filePath());
        }
    }

    // -------------------------------------------------------------------------
    // Worker drain loop — runs on each worker thread
    // -------------------------------------------------------------------------

    private void drainLoop() {
        log.info("Ingestion worker started: {}", Thread.currentThread().getName());
        while (!Thread.currentThread().isInterrupted()) {
            try {
                // Blocks until an event is available
                FileEvent event = queue.take();
                if (pipeline != null) {
                    pipeline.handle(event);
                } else {
                    log.warn("Pipeline not set, dropping event: {}", event);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                // Don't let a single bad event crash the worker
                log.error("Error processing ingestion event", e);
            }
        }
        log.info("Ingestion worker stopped: {}", Thread.currentThread().getName());
    }
}
