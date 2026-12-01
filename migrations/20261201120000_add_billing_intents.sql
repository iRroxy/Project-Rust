CREATE TABLE billing_intents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id         UUID NULL REFERENCES users(id) ON DELETE SET NULL,
    idempotency_key TEXT NOT NULL,
    package_id      TEXT NOT NULL,
    target_plan     TEXT NOT NULL CHECK (target_plan IN ('free', 'pro', 'enterprise')),
    tokens_to_grant BIGINT NOT NULL CHECK (tokens_to_grant > 0),
    amount_cents    INT NOT NULL CHECK (amount_cents >= 0),
    currency        TEXT NOT NULL DEFAULT 'usd',
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'expired', 'cancelled')),
    completed_at    TIMESTAMPTZ NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, idempotency_key)
);

CREATE INDEX idx_billing_intents_tenant_created
    ON billing_intents (tenant_id, created_at DESC, id DESC);
