-- Add generated stored tsvector column for fast BM25-style full-text keyword recall
-- complementing pgvector dense cosine similarity search in hybrid RAG retrieval.
ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS tsv_content tsvector
        GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;

-- GIN inverted index over tsv_content for sub-millisecond exact-term, error-code,
-- and identifier keyword lookup.
CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv_content_gin
    ON document_chunks
    USING gin (tsv_content);
