CREATE TABLE payment_events (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    provider          TEXT NOT NULL DEFAULT 'billing_webhook',
    provider_event_id TEXT NOT NULL UNIQUE,
    event_type        TEXT NOT NULL,
    tenant_id         UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    intent_id         UUID NULL REFERENCES billing_intents(id) ON DELETE SET NULL,
    payload_hash      TEXT NOT NULL,
    payload_json      JSONB NOT NULL,
    processed_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_payment_events_tenant_created
    ON payment_events (tenant_id, created_at DESC);

CREATE UNIQUE INDEX idx_payment_events_intent_id
    ON payment_events (intent_id)
    WHERE intent_id IS NOT NULL;
