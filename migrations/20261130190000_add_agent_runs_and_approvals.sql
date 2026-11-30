CREATE TABLE IF NOT EXISTS agent_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    goal TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'idle',
            'planning',
            'executing',
            'awaiting_approval',
            'reflecting',
            'completed',
            'failed',
            'cancelled'
        )
    ),
    state_json JSONB NOT NULL CHECK (jsonb_typeof(state_json) = 'object'),
    plan_json JSONB NULL CHECK (plan_json IS NULL OR jsonb_typeof(plan_json) = 'object'),
    final_answer TEXT NULL,
    error_message TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_status_updated
    ON agent_runs (status, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_steps (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    step_id TEXT NOT NULL,
    step_index INTEGER NOT NULL CHECK (step_index >= 0),
    title TEXT NOT NULL,
    tool_name TEXT NULL,
    arguments_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL CHECK (
        status IN ('completed', 'failed', 'rejected', 'awaiting_approval')
    ),
    output TEXT NULL,
    duration_ms BIGINT NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, step_id)
);

CREATE INDEX IF NOT EXISTS idx_agent_steps_run_order
    ON agent_steps (run_id, step_index ASC, created_at ASC);

CREATE TABLE IF NOT EXISTS agent_approvals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    step_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'approved', 'rejected')
    ),
    decision_note TEXT NULL,
    decided_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_approvals_run_status_created
    ON agent_approvals (run_id, status, created_at DESC);
