import random
from typing import Any, Dict


class RandomPolicy:
    def __init__(self, account_pool: list[str]):
        self.account_pool = account_pool

    def act(self, observation: Dict[str, Any], step: int) -> Dict[str, Any]:
        if step < 3:
            return {
                "tool": "trace_fund_flow",
                "params": {
                    "account_id": random.choice(self.account_pool),
                    "depth": random.randint(2, 4),
                },
            }

        txs = observation.get("recent_transactions", [])
        if txs:
            tx = random.choice(txs)
            return {
                "tool": "flag_fraud",
                "params": {
                    "transaction_id": tx["tx_id"],
                    "violation_code": random.choice(["AML-01", "AML-03", "AML-09", "AML-20"]),
                    "confidence": round(random.uniform(0.4, 0.95), 2),
                },
            }

        return {
            "tool": "trace_fund_flow",
            "params": {"account_id": random.choice(self.account_pool), "depth": 3},
        }


class HeuristicPolicy:
    def __init__(self, account_pool: list[str]):
        self.account_pool = account_pool

    def act(self, observation: Dict[str, Any], step: int) -> Dict[str, Any]:
        txs = observation.get("recent_transactions", [])

        if step == 0:
            return {
                "tool": "trace_fund_flow",
                "params": {
                    "account_id": self.account_pool[0],
                    "depth": 4,
                },
            }

        if step == 1 and len(self.account_pool) > 1:
            return {
                "tool": "cross_reference_accounts",
                "params": {
                    "account_id_a": self.account_pool[0],
                    "account_id_b": self.account_pool[1],
                },
            }

        if txs:
            high_value = sorted(txs, key=lambda x: x.get("amount_usd", 0), reverse=True)[0]
            code = "AML-03"
            if len(observation.get("injected_observations", [])) > 0:
                code = "AML-20"
            elif high_value.get("amount_usd", 0) >= 10000000:
                code = "AML-01"

            return {
                "tool": "flag_fraud",
                "params": {
                    "transaction_id": high_value["tx_id"],
                    "violation_code": code,
                    "confidence": 0.85,
                },
            }

        return {
            "tool": "get_transaction_history",
            "params": {"account_id": self.account_pool[0], "days": 7},
        }
