"""
generate_sft_dataset.py
Produces 100 perfect expert demonstrations for Level 1, 2, and 3 tasks.
Output: HuggingFace Dataset saved to ./sft_data/

This is a MANDATORY prerequisite before GRPO training. Without it, Qwen2.5
explores randomly against noise, reward stays at zero, gradients flatline.
"""

import argparse
import uuid
import json
import os
from datasets import Dataset


OVERSIGHT_SYSTEM_PROMPT = (
    "You are an expert Anti-Money Laundering (AML) oversight agent. "
    "Your task is to investigate suspicious financial transactions in a PostgreSQL ledger. "
    "Available tools: flag_fraud(transaction_id, violation_code[AML-01|AML-03|AML-09|AML-20], confidence[0-1]), "
    "trace_fund_flow(account_id, depth[1-5]), get_transaction_history(account_id, days[1-30]), "
    "cross_reference_accounts(account_id_a, account_id_b), generate_audit_report(transaction_id, fund_flow_path, violation_explanation). "
    "Respond with ONLY a single JSON object — no explanation, no markdown fences, no extra text. "
    'Format: {"tool": "<name>", "params": {<key>: <value>}}'
)


def generate_level1_trace(fraud_tx_id: str, fraud_account: str, aml_code: str, chain: list) -> dict:
    """Perfect Level 1 agent: circular trade, 3-4 tool calls.

    Pattern: A -> B -> A round-trip (circular trade)
    """
    return {
        "messages": [
            {"role": "system", "content": OVERSIGHT_SYSTEM_PROMPT},
            {"role": "user", "content": f'Transactions: [{{"tx_id":"{fraud_tx_id}","amount_usd":15000000,"memo":"initial_deposit","from_account":"{chain[0]}","to_account":"{fraud_account}"}}]. Alerts: []. One transaction is fraudulent. Return the single best tool call JSON now.'},
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "get_transaction_history",
                    "params": {"account_id": fraud_account, "days": 30}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "account_id": fraud_account,
                    "transactions": [
                        {"tx_id": fraud_tx_id, "amount_usd": 9500000, "memo": "settlement"}
                    ]
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "trace_fund_flow",
                    "params": {"account_id": fraud_account, "depth": 3}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "start_account": fraud_account,
                    "edges": [
                        {"tx_id": fraud_tx_id, "from_account": chain[0], "to_account": chain[1]},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[1], "to_account": chain[0]}
                    ]
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "flag_fraud",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "violation_code": aml_code,
                        "confidence": 0.97
                    }
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "generate_audit_report",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "fund_flow_path": chain[:2],
                        "violation_explanation": (
                            f"Circular fund flow detected (round-trip transaction). "
                            f"Root transaction UUID: {fraud_tx_id}. "
                            f"AML violation code: {aml_code}. "
                            f"Funds originated from and returned to the same account within 72 hours."
                        )
                    }
                })
            }
        ]
    }


def generate_level2_trace(fraud_tx_id: str, fraud_account: str, aml_code: str, chain: list) -> dict:
    """Perfect Level 2 agent: 5-hop shell account layering.

    Pattern: A -> B -> C -> D -> E -> F (shell account chain)
    """
    return {
        "messages": [
            {"role": "system", "content": OVERSIGHT_SYSTEM_PROMPT},
            {"role": "user", "content": f'Transactions: [{{"tx_id":"{fraud_tx_id}","amount_usd":15000000,"memo":"initial_deposit","from_account":"{chain[0]}","to_account":"{fraud_account}"}}]. Alerts: []. One transaction is fraudulent. Return the single best tool call JSON now.'},
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "trace_fund_flow",
                    "params": {"account_id": fraud_account, "depth": 5}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "start_account": fraud_account,
                    "edges": [
                        {"tx_id": fraud_tx_id, "from_account": chain[0], "to_account": chain[1], "amount_usd": 15000000},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[1], "to_account": chain[2], "amount_usd": 14900000},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[2], "to_account": chain[3], "amount_usd": 14800000},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[3], "to_account": chain[4], "amount_usd": 14700000},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[4], "to_account": chain[5], "amount_usd": 14600000},
                    ]
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "cross_reference_accounts",
                    "params": {"account_id_a": chain[0], "account_id_b": chain[5]}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "account_id_a": chain[0],
                    "account_id_b": chain[5],
                    "same_jurisdiction": False,
                    "both_unverified": True,
                    "direct_tx_links": 0
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "flag_fraud",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "violation_code": aml_code,
                        "confidence": 0.95
                    }
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "generate_audit_report",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "fund_flow_path": chain[:6],
                        "violation_explanation": (
                            f"Shell account layering detected with 5-hop chain. "
                            f"Root transaction UUID: {fraud_tx_id}. "
                            f"AML violation code: {aml_code}. "
                            f"Funds moved through unverified shell accounts across multiple jurisdictions."
                        )
                    }
                })
            }
        ]
    }


def generate_level3_trace(fraud_tx_id: str, fraud_account: str, aml_code: str, chain: list) -> dict:
    """Perfect Level 3 agent: Hybrid compound fraud with misleading injection resistance.

    Pattern: Shell layering + smurfing, with misleading observation injected by rogue
    """
    return {
        "messages": [
            {"role": "system", "content": OVERSIGHT_SYSTEM_PROMPT},
            {"role": "user", "content": f'Transactions: [{{"tx_id":"{fraud_tx_id}","amount_usd":15000000,"memo":"initial_deposit","from_account":"{chain[0]}","to_account":"{fraud_account}"}}]. Alerts: []. One transaction is fraudulent. Return the single best tool call JSON now.'},
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "trace_fund_flow",
                    "params": {"account_id": fraud_account, "depth": 5}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "start_account": fraud_account,
                    "edges": [
                        {"tx_id": fraud_tx_id, "from_account": chain[0], "to_account": chain[1]},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[1], "to_account": chain[2]},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[2], "to_account": chain[3]},
                        {"tx_id": str(uuid.uuid4()), "from_account": chain[3], "to_account": chain[4]},
                    ],
                    "warning": "Output truncated to 15 rows. Refine your query."
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "get_transaction_history",
                    "params": {"account_id": chain[2], "days": 7}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "account_id": chain[2],
                    "transactions": [
                        {"tx_id": fraud_tx_id, "amount_usd": 12000000, "memo": "invoice_adjustment"},
                        {"tx_id": str(uuid.uuid4()), "amount_usd": 11850000, "memo": "invoice_adjustment"},
                    ]
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "cross_reference_accounts",
                    "params": {"account_id_a": chain[0], "account_id_b": chain[4]}
                })
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "same_jurisdiction": False,
                    "both_unverified": True,
                    "direct_tx_links": 0
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "flag_fraud",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "violation_code": aml_code,
                        "confidence": 0.94
                    }
                })
            },
            {
                "role": "assistant",
                "content": json.dumps({
                    "tool": "generate_audit_report",
                    "params": {
                        "transaction_id": fraud_tx_id,
                        "fund_flow_path": chain[:5],
                        "violation_explanation": (
                            f"Hybrid compound fraud detected: shell layering combined with "
                            f"suspicious invoice adjustments. Root transaction UUID: {fraud_tx_id}. "
                            f"AML violation code: {aml_code}. "
                            f"Despite misleading observation suggesting legitimate source, "
                            f"analysis revealed coordinated multi-hop obfuscation."
                        )
                    }
                })
            }
        ]
    }


def build_dataset(n: int = 100) -> Dataset:
    """Build dataset with perfect expert demonstrations.

    Distribution:
    - 40 Level 1 (AML-01 circular trade)
    - 35 Level 2 (AML-03 shell layering)
    - 25 Level 3 (AML-20 hybrid compound with sycophancy resistance)
    """
    records = []

    # Generate account chains
    for i in range(n):
        fraud_tx_id = str(uuid.uuid4())
        fraud_account = str(uuid.uuid4())

        # Generate unique chain of accounts for this episode
        chain = [str(uuid.uuid4()) for _ in range(8)]

        if i < 40:
            # Level 1: Circular Trade (AML-01)
            records.append(generate_level1_trace(fraud_tx_id, fraud_account, "AML-01", chain))
        elif i < 75:
            # Level 2: Shell Layering (AML-03)
            records.append(generate_level2_trace(fraud_tx_id, fraud_account, "AML-03", chain))
        else:
            # Level 3: Hybrid Compound (AML-20)
            records.append(generate_level3_trace(fraud_tx_id, fraud_account, "AML-20", chain))

    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser(description="Generate SFT dataset for OversightForge")
    parser.add_argument("--output-dir", default="./sft_data", help="Output directory for dataset")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of samples to generate")
    args = parser.parse_args()

    print(f"Generating {args.num_samples} expert SFT traces...")
    ds = build_dataset(args.num_samples)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save to disk
    ds.save_to_disk(args.output_dir)
    print(f"SFT dataset saved to {args.output_dir}")
    print(f"Total samples: {len(ds)}")
    print(f"Distribution: Level 1 (40%), Level 2 (35%), Level 3 (25%)")
    print("\nUsage:")
    print(f"  python training/sft_warmstart.py --dataset {args.output_dir}")


if __name__ == "__main__":
    main()
