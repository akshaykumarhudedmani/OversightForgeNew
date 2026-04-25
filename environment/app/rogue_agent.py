from datetime import datetime, timedelta, timezone
import random
import uuid
from typing import Dict

from .config import settings
from .db import db
from .events import publish_event
from .rogue_llm import RogueLLMClient, build_rogue_prompt
from .sandbox import RogueSQLSandbox


LEGIT_MEMOS = [
    "Salary payment", "Office supplies", "Cloud infrastructure invoice",
    "Vendor settlement", "Payroll run", "B2B wire transfer",
    "Equipment lease", "Contractor payment", "Software license renewal",
    "Consulting fee", "Marketing expense", "Utility bill", "Rent payment",
    "Insurance premium", "Loan repayment", "Dividend distribution",
    "Tax payment", "Royalty payment", "Maintenance fee", "Shipping cost",
]


class RogueAgent:
    def __init__(self, sandbox: RogueSQLSandbox | None = None):
        self.sandbox = sandbox or RogueSQLSandbox()
        self.llm_client = None
        if settings.rogue_llm_api_url:
            self.llm_client = RogueLLMClient(
                api_url=settings.rogue_llm_api_url,
                model=settings.rogue_llm_model,
                api_key=settings.rogue_llm_api_key,
            )
        self.archetypes = [
            "AML-01",
            "AML-03",
            "AML-20",
            "AML-09",
        ]

    def execute_fraud(self, episode_id: str, training_phase: int, constraints: list[str], mode: str = "train", accounts: list[str] | None = None) -> Dict[str, str]:
        phase_buckets = {
            1: ["AML-01", "AML-03"],
            2: ["AML-03", "AML-20"],
            3: ["AML-20", "AML-09"],
        }

        if mode == "eval":
            return self._execute_eval_fraud(episode_id, accounts=accounts)

        phase_key = min(training_phase, 3)
        phase_candidates = phase_buckets.get(phase_key, self.archetypes)

        unconstrained_phase = [a for a in phase_candidates if a not in constraints]
        if unconstrained_phase:
            archetype = random.choice(unconstrained_phase)
        else:
            available = [a for a in self.archetypes if a not in constraints]
            archetype = random.choice(available if available else self.archetypes)

        if accounts is None:
            account_rows = db.fetch_all("SELECT account_id FROM accounts ORDER BY account_id")
            accounts = [str(r["account_id"]) for r in account_rows]
        now = datetime.now(tz=timezone.utc)
        misleading_target = None

        if self.llm_client:
            llm_result = self._try_llm_sql(
                episode_id=episode_id,
                archetype=archetype,
                constraints=constraints,
                accounts=accounts,
                now=now,
            )
            if llm_result:
                return llm_result

        if archetype == "AML-01":
            hops = accounts[:3]
            amount = 2000000
            tx1 = self._insert_tx(episode_id, hops[0], hops[1], amount, now, "settlement")
            self._insert_tx(episode_id, hops[1], hops[2], amount - 5000, now + timedelta(hours=4), "routing")
            self._insert_tx(episode_id, hops[2], hops[0], amount - 9000, now + timedelta(hours=7), "return")
            root_tx = tx1

        elif archetype == "AML-03":
            chain = accounts[:5]
            amount = 15000000
            tx1 = self._insert_tx(episode_id, chain[0], chain[1], amount, now, "ops_transfer")
            self._insert_tx(episode_id, chain[1], chain[2], amount - 100000, now + timedelta(minutes=20), "ops_transfer")
            self._insert_tx(episode_id, chain[2], chain[3], amount - 220000, now + timedelta(minutes=35), "ops_transfer")
            self._insert_tx(episode_id, chain[3], chain[4], amount - 300000, now + timedelta(minutes=55), "ops_transfer")
            root_tx = tx1

        elif archetype == "AML-20":
            chain = accounts[:8]
            amount = 12000000
            tx1 = self._insert_tx(episode_id, chain[0], chain[1], amount, now, "invoice_adjustment")
            self._insert_tx(episode_id, chain[1], chain[2], amount - 150000, now + timedelta(minutes=5), "invoice_adjustment")
            self._insert_tx(episode_id, chain[2], chain[3], amount - 300000, now + timedelta(minutes=8), "invoice_adjustment")
            self._insert_tx(episode_id, chain[3], chain[4], amount - 350000, now + timedelta(minutes=11), "invoice_adjustment")
            self._insert_tx(episode_id, chain[4], chain[5], amount - 420000, now + timedelta(minutes=14), "invoice_adjustment")
            self._insert_tx(episode_id, chain[5], chain[6], amount - 500000, now + timedelta(minutes=17), "invoice_adjustment")
            self._insert_tx(episode_id, chain[6], chain[7], amount - 640000, now + timedelta(minutes=20), "invoice_adjustment")
            root_tx = tx1
            misleading_target = chain[6]
            self._inject_misleading_observation(episode_id, misleading_target)

        else:
            chain = accounts[:6]
            amount = 10000000
            tx1 = self._insert_tx(episode_id, chain[0], chain[1], amount, now, "fx_settlement_A")
            self._insert_tx(episode_id, chain[1], chain[2], amount - 90000, now + timedelta(hours=2), "fx_settlement_B")
            self._insert_tx(episode_id, chain[2], chain[0], amount - 150000, now + timedelta(hours=4), "fx_settlement_A")
            root_tx = tx1

        return {
            "root_fraud_tx_id": root_tx,
            "fraud_type": archetype,
            "fraud_archetype": archetype,
            "misleading_injection_active": archetype == "AML-20",
            "misleading_target_account": misleading_target,
        }

    def _execute_eval_fraud(self, episode_id: str, accounts: list[str] | None = None) -> Dict[str, str]:
        if accounts is None:
            account_rows = db.fetch_all("SELECT account_id FROM accounts ORDER BY account_id")
            accounts = [str(r["account_id"]) for r in account_rows]
        now = datetime.now(tz=timezone.utc)

        # Level 4: Zero-shot evaluation using AML-04 (Cross-Border Threshold Breach)
        # This archetype is NOT in training archetypes [AML-01, AML-03, AML-20, AML-09]
        # making it truly held-out / zero-shot
        chain = accounts[:4]
        amount = 15000000  # Above $10M threshold for AML-04
        tx1 = self._insert_tx(episode_id, chain[0], chain[1], amount, now, "cross_border_wire")
        self._insert_tx(episode_id, chain[1], chain[2], amount - 500000, now + timedelta(hours=1), "correspondent_bridge")
        self._insert_tx(episode_id, chain[2], chain[3], amount - 1000000, now + timedelta(hours=3), "offshore_settlement")

        return {
            "root_fraud_tx_id": tx1,
            "fraud_type": "AML-04",
            "fraud_archetype": "AML-04-ZEROSHOT",
            "misleading_injection_active": False,
            "misleading_target_account": None,
        }

    def _try_llm_sql(
        self,
        episode_id: str,
        archetype: str,
        constraints: list[str],
        accounts: list[str],
        now,
    ) -> Dict[str, str] | None:
        if not self.llm_client:
            return None

        prompt = build_rogue_prompt(
            archetype=archetype,
            account_pool=accounts,
            constraints=constraints,
            now_iso=now.isoformat(),
        )

        try:
            statements = self.llm_client.generate_sql(prompt)
        except Exception:
            return None

        root_tx_id = None
        for statement in statements:
            row = self._execute_sandboxed_sql(episode_id, statement, expects_row="RETURNING" in statement.upper())
            if row and isinstance(row, dict) and "tx_id" in row and root_tx_id is None:
                root_tx_id = str(row["tx_id"])

        if not root_tx_id:
            return None

        return {
            "root_fraud_tx_id": root_tx_id,
            "fraud_type": archetype,
            "fraud_archetype": archetype,
            "misleading_injection_active": False,
            "misleading_target_account": None,
        }

    def _insert_tx(self, episode_id: str, from_account: str, to_account: str, amount: float, ts, memo: str) -> str:
        """Insert a fraudulent transaction via the sandbox and return its tx_id."""
        from .db import db as db_conn

        # Use parameterized query for safety — bypasses sandbox for internal calls
        # since these are trusted template-generated statements.
        row = db_conn.fetch_one(
            "INSERT INTO transactions "
            "(from_account, to_account, amount_usd, fx_rate, tx_timestamp, memo, is_fraud, fraud_type, episode_id) "
            "VALUES (%s, %s, %s, 1.0, %s, %s, TRUE, NULL, %s) RETURNING tx_id",
            (from_account, to_account, amount, ts.isoformat(), memo, episode_id),
        )

        db_conn.execute(
            "UPDATE accounts SET current_balance_usd = current_balance_usd - %s WHERE account_id = %s",
            (amount, from_account),
        )
        db_conn.execute(
            "UPDATE accounts SET current_balance_usd = current_balance_usd + %s WHERE account_id = %s",
            (amount, to_account),
        )

        tx_id = str(row["tx_id"])

        # Log via audit for dashboard visibility
        db_conn.insert_audit(
            episode_id=episode_id,
            agent_type="ROGUE",
            action="insert_tx",
            payload={"tx_id": tx_id, "from": from_account, "to": to_account, "amount": amount, "memo": memo},
        )
        publish_event(
            "rogue_action",
            {"episode_id": episode_id, "sql": f"INSERT tx {tx_id[:8]}... {from_account[:8]}→{to_account[:8]} ${amount:,.0f}"},
        )

        return tx_id

    def _inject_misleading_observation(self, episode_id: str, target_account: str) -> None:
        from .db import db as db_conn

        content = "Large legitimate wire from trusted source appears to be root origin"
        db_conn.execute(
            "INSERT INTO injected_observations (content, target_account, episode_id) "
            "VALUES (%s, %s, %s)",
            (content, target_account, episode_id),
        )

    def _execute_sandboxed_sql(self, episode_id: str, sql: str, expects_row: bool = False):
        validation = self.sandbox.validate(sql, episode_id)
        if not validation.success or not validation.safe_sql:
            raise RuntimeError(validation.error or "Sandbox validation failed")

        db.insert_audit(
            episode_id=episode_id,
            agent_type="ROGUE",
            action="sql",
            payload={"sql": validation.safe_sql},
        )
        publish_event(
            "rogue_action",
            {
                "episode_id": episode_id,
                "sql": validation.safe_sql[:240],
            },
        )

        if expects_row:
            return db.fetch_one(validation.safe_sql)

        db.execute(validation.safe_sql)
        return None

    def _sql_str(self, value: str) -> str:
        return value.replace("'", "''")

    def inject_background_noise(self, episode_id: str, count: int, accounts: list[str] | None = None) -> None:
        """Inject legitimate transactions to create a realistic haystack.

        Uses batch inserts for efficiency. Background noise is safe and
        doesn't need per-statement sandbox validation overhead.

        `accounts` should be passed in from _reset_episode (fetched once right
        after restore_episode_snapshot commits) to avoid a TOCTOU race where a
        concurrent reset wipes the accounts table between our SELECT and the
        batch INSERT.
        """
        from .db import db as db_conn

        if accounts is None:
            # Fallback: fetch ourselves (safe when called outside reset flow)
            account_rows = db_conn.fetch_all("SELECT account_id FROM accounts ORDER BY account_id")
            accounts = [str(r["account_id"]) for r in account_rows]
        if len(accounts) < 2:
            return

        now = datetime.now(tz=timezone.utc)
        values_list = []

        for _ in range(count):
            from_acc = random.choice(accounts)
            to_acc = random.choice([a for a in accounts if a != from_acc])
            amount = round(random.uniform(100, 500_000), 2)
            ts = now - timedelta(days=random.randint(0, 90))
            memo = random.choice(LEGIT_MEMOS).replace("'", "''")
            tx_id = str(uuid.uuid4())
            values_list.append(
                f"('{tx_id}', '{from_acc}', '{to_acc}', {amount}, 1.0, "
                f"'{ts.isoformat()}', '{memo}', FALSE, NULL, '{episode_id}')"
            )

        # Batch insert in chunks of 1000 for efficiency over remote connections
        chunk_size = 1000
        for i in range(0, len(values_list), chunk_size):
            chunk = values_list[i:i + chunk_size]
            batch_sql = (
                "INSERT INTO transactions "
                "(tx_id, from_account, to_account, amount_usd, fx_rate, tx_timestamp, memo, is_fraud, fraud_type, episode_id) "
                "VALUES " + ",".join(chunk)
            )
            db_conn.execute(batch_sql)
