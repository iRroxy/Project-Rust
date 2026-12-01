-- The default tenant predates the billing paths and has no opening ledger entry.
INSERT INTO token_ledger (tenant_id, entry_type, delta, balance_after, reference_id, metadata)
SELECT id, 'grant', 10000000, 10000000, 'default-tenant-grant', '{"reason":"starter_grant"}'
FROM tenants
WHERE id = '00000000-0000-0000-0000-000000000000'
ON CONFLICT DO NOTHING;
