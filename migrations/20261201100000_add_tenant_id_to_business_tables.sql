ALTER TABLE conversations ADD COLUMN tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000' REFERENCES tenants(id) ON DELETE CASCADE;
CREATE INDEX idx_conversations_tenant_created ON conversations (tenant_id, created_at DESC);

ALTER TABLE document_chunks ADD COLUMN tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000' REFERENCES tenants(id) ON DELETE CASCADE;
ALTER TABLE document_chunks DROP CONSTRAINT uq_document_chunks_doc_hash;
ALTER TABLE document_chunks ADD CONSTRAINT uq_document_chunks_tenant_doc_hash UNIQUE (tenant_id, document_id, content_hash);
DROP INDEX IF EXISTS idx_document_chunks_document_id;
CREATE INDEX idx_document_chunks_tenant_doc_chunk ON document_chunks (tenant_id, document_id, chunk_index);

ALTER TABLE agent_runs ADD COLUMN tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000' REFERENCES tenants(id) ON DELETE CASCADE;
CREATE INDEX idx_agent_runs_tenant_updated ON agent_runs (tenant_id, updated_at DESC, created_at DESC);

ALTER TABLE user_memories ADD COLUMN tenant_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000' REFERENCES tenants(id) ON DELETE CASCADE;
ALTER TABLE user_memories DROP CONSTRAINT user_memories_pkey;
ALTER TABLE user_memories ADD CONSTRAINT user_memories_pkey PRIMARY KEY (tenant_id, scope_hash, embedding_identity, content_hash);
