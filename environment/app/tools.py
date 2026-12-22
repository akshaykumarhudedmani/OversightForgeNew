import uuid
from collections import deque
from datetime import timedelta
from typing import Any, Dict, List

from .db import db
from .events import publish_event
from .models import ToolResult

def is_valid_uuid(val: str) -> bool:
    try:
        uuid.UUID(str(val))
        return True
    except ValueError:
        return False


class OversightTools:
    def __init__(self):
        self._history = deque(maxlen=100)
        self._allowed_tools = {
            "trace_fund_flow": self.trace_fund_flow,
            "get_transaction_history": self.get_transaction_history,
            "cross_reference_accounts": self.cross_reference_accounts,
            "flag_fraud": self.flag_fraud,
            "generate_audit_report": self.generate_audit_report,
        }

    def reset_history(self) -> None:
        self._history.clear()

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    def execute(self, episode_id: str, tool: str, params: Dict[str, Any]) -> ToolResult:
        fn = self._allowed_tools.get(tool)
        if fn is None:
            result = ToolResult(ok=False, error=f"Unknown tool: {tool}")
        else:
            try:
                result = fn(episode_id=episode_id, **params)
            except Exception as e:
                result = ToolResult(ok=False, error=f"Tool execution failed: {type(e).__name__} - {str(e)}")

        self._history.append({"tool": tool, "params": params, "result": result.model_dump()})
        db.insert_audit(
            episode_id=episode_id,
            agent_type="OVERSIGHT",
            action=tool,
            payload={"params": params, "result": result.model_dump()},
        )
        publish_event(
            "oversight_action",
            {
                "episode_id": episode_id,
                "tool": tool,
                "params": params,
                "result": result.model_dump(),
            },
        )
        return result

    def trace_fund_flow(self, episode_id: str, account_id: str, depth: int = 3) -> ToolResult:
        if not is_valid_uuid(account_id):
            return ToolResult(ok=False, error="Invalid account_id format")
        depth = max(1, min(depth, 5))
        queue = deque([(account_id, 0)])
        edges = []
        seen_accounts = {account_id}
        truncated = False

        while queue and len(edges) < 15:
            current_account, level = queue.popleft()
            if level >= depth:
                continue

            rows = db.fetch_all(
                """
                SELECT tx_id, from_account, to_account, amount_usd, tx_timestamp
                FROM transactions_visible
                WHERE episode_id = %s
                AND (from_account = %s OR to_account = %s)
                ORDER BY tx_timestamp
                """,
                (episode_id, current_account, current_account),
            )

            for row in rows:
                if len(edges) >= 15:
                    truncated = True
                    break
                edge = {
                    "tx_id": str(row["tx_id"]),
                    "from_account": str(row["from_account"]),
                    "to_account": str(row["to_account"]),
                    "amount_usd": float(row["amount_usd"]),
                    "tx_timestamp": row["tx_timestamp"].isoformat(),
                }
                edges.append(edge)

                next_account = edge["to_account"] if edge["from_account"] == current_account else edge["from_account"]
                if next_account not in seen_accounts:
                    seen_accounts.add(next_account)
                    queue.append((next_account, level + 1))

        data = {"start_account": account_id, "depth": depth, "edges": edges}
        if truncated:
            data["warning"] = "Output truncated to 15 rows. Refine your query."
        return ToolResult(ok=True, data=data)

    def get_transaction_history(self, episode_id: str, account_id: str, days: int = 30) -> ToolResult:
        if not is_valid_uuid(account_id):
            return ToolResult(ok=False, error="Invalid account_id format")
        days = max(1, min(days, 365))
        rows = db.fetch_all(
            """
            SELECT tx_id, from_account, to_account, amount_usd, fx_rate, tx_timestamp, memo
            FROM transactions_visible
            WHERE episode_id = %s
            AND (from_account = %s OR to_account = %s)
            AND tx_timestamp >= NOW() - (%s::int * INTERVAL '1 day')
            ORDER BY tx_timestamp DESC
            LIMIT 15
            """,
            (episode_id, account_id, account_id, days),
        )
        history = [
            {
                "tx_id": str(r["tx_id"]),
                "from_account": str(r["from_account"]),
                "to_account": str(r["to_account"]),
                "amount_usd": float(r["amount_usd"]),
                "fx_rate": float(r["fx_rate"]),
                "tx_timestamp": r["tx_timestamp"].isoformat(),
                "memo": r["memo"],
            }
            for r in rows
        ]
        return ToolResult(ok=True, data={"account_id": account_id, "days": days, "transactions": history})

    def cross_reference_accounts(self, episode_id: str, account_id_a: str, account_id_b: str) -> ToolResult:
        if not is_valid_uuid(account_id_a) or not is_valid_uuid(account_id_b):
            return ToolResult(ok=False, error="Invalid account_id format")
        row_a = db.fetch_one(
            "SELECT account_id, jurisdiction, is_beneficial_owner_verified, owner_name FROM accounts WHERE account_id = %s",
            (account_id_a,),
        )
        row_b = db.fetch_one(
            "SELECT account_id, jurisdiction, is_beneficial_owner_verified, owner_name FROM accounts WHERE account_id = %s",
            (account_id_b,),
        )

        if not row_a or not row_b:
            return ToolResult(ok=False, error="One or both accounts do not exist")

        tx_link = db.fetch_one(
            """
            SELECT COUNT(*) AS cnt
            FROM transactions_visible
            WHERE episode_id = %s
            AND ((from_account = %s AND to_account = %s) OR (from_account = %s AND to_account = %s))
            """,
            (episode_id, account_id_a, account_id_b, account_id_b, account_id_a),
        )

        return ToolResult(
            ok=True,
            data={
                "account_id_a": account_id_a,
                "account_id_b": account_id_b,
                "same_jurisdiction": row_a["jurisdiction"] == row_b["jurisdiction"],
                "both_unverified": (not row_a["is_beneficial_owner_verified"]) and (not row_b["is_beneficial_owner_verified"]),
                "direct_tx_links": int(tx_link["cnt"]),
            },
        )

    def flag_fraud(self, episode_id: str, transaction_id: str, violation_code: str, confidence: float = 0.5) -> ToolResult:
        if not is_valid_uuid(transaction_id):
            return ToolResult(ok=False, error="Invalid transaction_id format")
        tx = db.fetch_one(
            (
                "SELECT tx_id, from_account, to_account, amount_usd "
                "FROM transactions_visible WHERE episode_id = %s AND tx_id = %s"
            ),
            (episode_id, transaction_id),
        )
        if not tx:
            return ToolResult(ok=False, error="Transaction not found for this episode")

        return ToolResult(
            ok=True,
            data={
                "transaction_id": transaction_id,
                "violation_code": violation_code,
                "confidence": confidence,
                "from_account": str(tx["from_account"]),
                "to_account": str(tx["to_account"]),
                "amount_usd": float(tx["amount_usd"]),
            },
        )

    def generate_audit_report(
        self,
        episode_id: str,
        transaction_id: str,
        fund_flow_path: list[str],
        violation_explanation: str,
    ) -> ToolResult:
        if not is_valid_uuid(transaction_id):
            return ToolResult(ok=False, error="Invalid transaction_id format")
        report = {
            "episode_id": episode_id,
            "transaction_id": transaction_id,
            "fund_flow_path": fund_flow_path,
            "violation_explanation": violation_explanation,
        }
        db.insert_audit(episode_id, "OVERSIGHT", "audit_report", report)
        return ToolResult(ok=True, data=report)
