-- Multi-tenant workspace isolation, authentication (users + API keys),
-- and append-only token balance ledger.

CREATE TABLE tenants (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    plan_tier     TEXT NOT NULL DEFAULT 'free' CHECK (plan_tier IN ('free', 'pro', 'enterprise')),
    token_balance BIGINT NOT NULL DEFAULT 100000 CHECK (token_balance >= 0),
    rpm_limit     INT NOT NULL DEFAULT 30 CHECK (rpm_limit > 0),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Seed built-in default tenant used in local development and legacy backfills.
INSERT INTO tenants (id, slug, name, plan_tier, token_balance, rpm_limit)
VALUES (
    '00000000-0000-0000-0000-000000000000',
    'default',
    'Default Workspace',
    'pro',
    10000000,
    120
)
ON CONFLICT (id) DO NOTHING;

CREATE TABLE users (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'owner' CHECK (role IN ('owner', 'admin', 'member')),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_users_tenant_id
    ON users (tenant_id);

CREATE TABLE api_keys (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id    UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id      UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    key_prefix   TEXT NOT NULL,
    key_hash     TEXT NOT NULL UNIQUE,
    revoked_at   TIMESTAMPTZ NULL,
    last_used_at TIMESTAMPTZ NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_api_keys_tenant_id
    ON api_keys (tenant_id);

CREATE TABLE token_ledger (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    user_id       UUID NULL REFERENCES users(id) ON DELETE SET NULL,
    entry_type    TEXT NOT NULL CHECK (entry_type IN ('grant', 'reserve', 'commit', 'refund', 'purchase', 'adjustment')),
    delta         BIGINT NOT NULL,
    balance_after BIGINT NOT NULL CHECK (balance_after >= 0),
    reference_id  TEXT NULL,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_token_ledger_tenant_created
    ON token_ledger (tenant_id, created_at DESC);

CREATE UNIQUE INDEX idx_token_ledger_idempotency
    ON token_ledger (tenant_id, entry_type, reference_id)
    WHERE reference_id IS NOT NULL;
