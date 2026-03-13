package com.semanticsearch.ingestion;

import com.semanticsearch.model.FileEvent;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.*;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.EnumSet;
import java.util.Set;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.function.Consumer;

/**
 * Watches a directory tree for file changes and emits FileEvents.
 *
 * Uses Java NIO WatchService — OS-native (inotify on Linux, FSEvents on Mac).
 * Much more efficient than polling: zero CPU usage when no files change.
 *
 * Design:
 *   - Runs on its own daemon thread (doesn't block the caller)
 *   - Emits FileEvents to a callback (IngestionPipeline in production)
 *   - Supports recursive watching via file tree walk on startup
 *   - Filters to supported file types (.txt, .md, .pdf)
 *
 * Why a BlockingQueue internally?
 *   WatchService can fire burst events (e.g., saving a large file triggers
 *   multiple MODIFY events). The queue buffers them; the pipeline processes
 *   at its own pace. This is the producer-consumer pattern — good to know
 *   for system design interviews.
 */
public class FileWatcher implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(FileWatcher.class);

    private static final Set<String> SUPPORTED_EXTENSIONS = Set.of(".txt", ".md", ".pdf");

    private final Path watchDir;
    private final Consumer<FileEvent> eventHandler;
    private final WatchService watchService;
    private final BlockingQueue<FileEvent> eventQueue;

    private volatile boolean running = false;
    private Thread watchThread;
    private Thread dispatchThread;

    public FileWatcher(Path watchDir, Consumer<FileEvent> eventHandler) throws IOException {
        this.watchDir = watchDir;
        this.eventHandler = eventHandler;
        this.watchService = FileSystems.getDefault().newWatchService();
        this.eventQueue = new LinkedBlockingQueue<>(1000);
    }

    /**
     * Starts the watcher. Non-blocking — spawns background daemon threads.
     */
    public void start() throws IOException {
        if (running) return;
        running = true;

        // Register the root directory and all subdirectories
        registerRecursively(watchDir);

        // Thread 1: polls WatchService and puts events onto the queue
        watchThread = new Thread(this::watchLoop, "file-watcher");
        watchThread.setDaemon(true);
        watchThread.start();

        // Thread 2: drains the queue and calls the event handler
        // Separating these ensures that a slow eventHandler doesn't block
        // OS-level WatchService event collection
        dispatchThread = new Thread(this::dispatchLoop, "file-dispatcher");
        dispatchThread.setDaemon(true);
        dispatchThread.start();

        log.info("FileWatcher started on: {}", watchDir);
    }

    public void stop() {
        running = false;
        watchThread.interrupt();
        dispatchThread.interrupt();
        log.info("FileWatcher stopped");
    }

    // -------------------------------------------------------------------------
    // Watch loop — runs on watchThread
    // -------------------------------------------------------------------------

    @SuppressWarnings("unchecked")
    private void watchLoop() {
        while (running) {
            WatchKey key;
            try {
                key = watchService.take(); // blocks until an event occurs
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }

            Path dir = (Path) key.watchable();

            for (WatchEvent<?> event : key.pollEvents()) {
                WatchEvent.Kind<?> kind = event.kind();

                // OVERFLOW means we missed some events (system was too slow).
                // Log and continue — better than crashing.
                if (kind == StandardWatchEventKinds.OVERFLOW) {
                    log.warn("WatchService OVERFLOW — some file events may have been missed");
                    continue;
                }

                WatchEvent<Path> pathEvent = (WatchEvent<Path>) event;
                Path fullPath = dir.resolve(pathEvent.context());

                // If a new directory was created, register it for watching too
                if (kind == StandardWatchEventKinds.ENTRY_CREATE && Files.isDirectory(fullPath)) {
                    try {
                        registerRecursively(fullPath);
                    } catch (IOException e) {
                        log.error("Failed to register new directory: {}", fullPath, e);
                    }
                    continue;
                }

                // Only process supported file types
                if (!isSupportedFile(fullPath)) continue;

                FileEvent fileEvent = toFileEvent(kind, fullPath.toString());
                if (fileEvent != null) {
                    boolean offered = eventQueue.offer(fileEvent);
                    if (!offered) {
                        log.warn("Event queue full, dropping event for: {}", fullPath);
                    }
                }
            }

            // Reset key — required to continue receiving events for this directory
            boolean valid = key.reset();
            if (!valid) {
                log.warn("WatchKey invalidated for: {}", dir);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Dispatch loop — runs on dispatchThread
    // -------------------------------------------------------------------------

    private void dispatchLoop() {
        while (running) {
            try {
                FileEvent event = eventQueue.take(); // blocks until an event is available
                try {
                    eventHandler.accept(event);
                } catch (Exception e) {
                    log.error("Error handling file event: {}", event, e);
                    // Don't let handler errors crash the dispatch loop
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private void registerRecursively(Path root) throws IOException {
        Files.walkFileTree(root, EnumSet.of(FileVisitOption.FOLLOW_LINKS), Integer.MAX_VALUE,
            new SimpleFileVisitor<>() {
                @Override
                public FileVisitResult preVisitDirectory(Path dir, BasicFileAttributes attrs) throws IOException {
                    dir.register(
                        watchService,
                        StandardWatchEventKinds.ENTRY_CREATE,
                        StandardWatchEventKinds.ENTRY_MODIFY,
                        StandardWatchEventKinds.ENTRY_DELETE
                    );
                    log.debug("Registered watch on: {}", dir);
                    return FileVisitResult.CONTINUE;
                }
            });
    }

    private boolean isSupportedFile(Path path) {
        if (Files.isDirectory(path)) return false;
        String name = path.getFileName().toString().toLowerCase();
        return SUPPORTED_EXTENSIONS.stream().anyMatch(name::endsWith);
    }

    private FileEvent toFileEvent(WatchEvent.Kind<?> kind, String filePath) {
        if (kind == StandardWatchEventKinds.ENTRY_CREATE) {
            return new FileEvent(FileEvent.EventType.CREATED, filePath);
        } else if (kind == StandardWatchEventKinds.ENTRY_MODIFY) {
            return new FileEvent(FileEvent.EventType.MODIFIED, filePath);
        } else if (kind == StandardWatchEventKinds.ENTRY_DELETE) {
            return new FileEvent(FileEvent.EventType.DELETED, filePath);
        }
        return null;
    }

    @Override
    public void close() throws IOException {
        stop();
        watchService.close();
    }
}
