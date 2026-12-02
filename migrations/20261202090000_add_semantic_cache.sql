CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE tenants ADD COLUMN kb_epoch BIGINT NOT NULL DEFAULT 1 CHECK (kb_epoch >= 1);

CREATE TABLE semantic_cache (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id               UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    query_hash              TEXT NOT NULL,
    query_text              TEXT NOT NULL,
    embedding               vector(1536) NOT NULL,
    embedding_identity      TEXT NOT NULL DEFAULT 'default',
    model_identity          TEXT NOT NULL,
    scope_key               TEXT NOT NULL DEFAULT '',
    kb_epoch                BIGINT NOT NULL CHECK (kb_epoch >= 1),
    response_text           TEXT NOT NULL,
    citations               JSONB NOT NULL DEFAULT '[]'::jsonb,
    saved_prompt_tokens     INT NOT NULL DEFAULT 0 CHECK (saved_prompt_tokens >= 0),
    saved_completion_tokens INT NOT NULL DEFAULT 0 CHECK (saved_completion_tokens >= 0),
    hit_count               BIGINT NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
    last_hit_at             TIMESTAMPTZ NULL,
    expires_at              TIMESTAMPTZ NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_semantic_cache_scope_query
        UNIQUE (tenant_id, model_identity, embedding_identity, scope_key, kb_epoch, query_hash)
);

CREATE INDEX idx_semantic_cache_embedding_hnsw
    ON semantic_cache USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_semantic_cache_tenant_lookup
    ON semantic_cache (tenant_id, model_identity, embedding_identity, scope_key, kb_epoch, expires_at DESC);

CREATE INDEX idx_semantic_cache_expires_at
    ON semantic_cache (expires_at);
