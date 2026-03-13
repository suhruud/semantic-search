package com.semanticsearch.model;

/**
 * Emitted by FileWatcher when a file change is detected.
 */
public record FileEvent(
    EventType type,
    String filePath
) {
    public enum EventType {
        CREATED,
        MODIFIED,
        DELETED
    }
}
