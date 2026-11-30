-- Store the source excerpts that were available when the assistant replied.
ALTER TABLE messages
    ADD COLUMN rag_metadata JSONB
    CHECK (rag_metadata IS NULL OR jsonb_typeof(rag_metadata) = 'object');
