-- NULL identifies existing vectors whose originating provider is unknown.
ALTER TABLE document_chunks ADD COLUMN embedding_identity TEXT;

CREATE INDEX idx_document_chunks_embedding_identity
    ON document_chunks (embedding_identity);
