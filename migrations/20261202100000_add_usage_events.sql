CREATE TABLE usage_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id UUID NULL REFERENCES users(id) ON DELETE SET NULL,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'fast',
    cache_status TEXT NOT NULL DEFAULT 'bypass' CHECK (cache_status IN ('hit', 'miss', 'bypass')),
    outcome TEXT NOT NULL DEFAULT 'ok' CHECK (outcome IN ('ok', 'error', 'interrupted')),
    input_tokens INT NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens INT NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    saved_tokens INT NOT NULL DEFAULT 0 CHECK (saved_tokens >= 0),
    latency_ms INT NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    estimated_cost_micros BIGINT NOT NULL DEFAULT 0 CHECK (estimated_cost_micros >= 0),
    saved_cost_micros BIGINT NOT NULL DEFAULT 0 CHECK (saved_cost_micros >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_usage_events_tenant_created ON usage_events (tenant_id, created_at DESC);
CREATE INDEX idx_usage_events_tenant_model_created ON usage_events (tenant_id, model, created_at DESC);
CREATE INDEX idx_agent_steps_tool_created ON agent_steps (run_id, tool_name, created_at DESC) WHERE tool_name IS NOT NULL;
