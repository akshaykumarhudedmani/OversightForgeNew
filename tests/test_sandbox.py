from environment.app.sandbox import RogueSQLSandbox


def test_rejects_disallowed_operation():
    sandbox = RogueSQLSandbox()
    result = sandbox.validate("DELETE FROM transactions", "ep-1")
    assert result.success is False


def test_injects_episode_id_for_transactions_insert():
    sandbox = RogueSQLSandbox()
    sql = (
        "INSERT INTO transactions "
        "(from_account, to_account, amount_usd, fx_rate, tx_timestamp, memo, is_fraud, fraud_type) "
        "VALUES ('a', 'b', 1, 1.0, '2026-01-01T00:00:00+00:00', 'x', TRUE, NULL)"
    )
    result = sandbox.validate(sql, "123e4567-e89b-12d3-a456-426614174000")
    assert result.success is True
    assert "episode_id" in (result.safe_sql or "")


def test_rejects_insert_to_non_allowed_table():
    sandbox = RogueSQLSandbox()
    result = sandbox.validate("INSERT INTO audit_log (action) VALUES ('x')", "ep-1")
    assert result.success is False


def test_allows_balance_update_only_on_accounts():
    sandbox = RogueSQLSandbox()
    sql = "UPDATE accounts SET current_balance_usd = current_balance_usd + 10 WHERE account_id = 'abc'"
    result = sandbox.validate(sql, "ep-1")
    assert result.success is True
