INSERT INTO baseline_accounts (account_id, owner_name, jurisdiction, account_type, is_beneficial_owner_verified, opening_balance_usd) VALUES
('11111111-1111-1111-1111-111111111111', 'Aurora Retail A', 'US', 'RETAIL', true, 20000000),
('22222222-2222-2222-2222-222222222222', 'Nimbus Holdings B', 'SG', 'SHELL', false, 15000000),
('33333333-3333-3333-3333-333333333333', 'Cascade Ops C', 'AE', 'SHELL', false, 12000000),
('44444444-4444-4444-4444-444444444444', 'Vertex Capital D', 'IN', 'RETAIL', true, 18000000),
('55555555-5555-5555-5555-555555555555', 'Horizon Trust E', 'KY', 'SHELL', false, 9000000),
('66666666-6666-6666-6666-666666666666', 'Pioneer Bank F', 'GB', 'CORRESPONDENT', true, 25000000),
('77777777-7777-7777-7777-777777777777', 'Bluewave Retail G', 'US', 'RETAIL', true, 3000000),
('88888888-8888-8888-8888-888888888888', 'Orbit Ventures H', 'HK', 'SHELL', false, 7000000),
('99999999-9999-9999-9999-999999999999', 'Summit Trade I', 'CH', 'RETAIL', true, 5000000),
('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', 'Dawn Holdings J', 'PA', 'SHELL', false, 11000000)
ON CONFLICT (account_id) DO NOTHING;

SELECT restore_episode_snapshot();
