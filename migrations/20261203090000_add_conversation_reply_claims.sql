ALTER TABLE messages
    ADD COLUMN reply_attempt_id UUID,
    ADD COLUMN reply_attempt_expires_at TIMESTAMPTZ,
    ADD COLUMN reply_message_id UUID REFERENCES messages (id) ON DELETE SET NULL;

CREATE INDEX idx_messages_reply_message_id ON messages (reply_message_id)
    WHERE reply_message_id IS NOT NULL;
