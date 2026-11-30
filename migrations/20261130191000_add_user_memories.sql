CREATE TABLE user_memories (
    scope_hash         TEXT NOT NULL,
    embedding_identity TEXT NOT NULL,
    content_hash       TEXT NOT NULL,
    kind               TEXT NOT NULL CHECK (kind IN ('preference', 'project_constraint', 'decision')),
    content            TEXT NOT NULL CHECK (char_length(content) BETWEEN 1 AND 400),
    embedding          vector(1536) NOT NULL CHECK (vector_norm(embedding) > 0),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (scope_hash, embedding_identity, content_hash)
);
