import argparse
import json
import requests


def main():
    parser = argparse.ArgumentParser(description="OversightForge API smoke test")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    health = requests.get(f"{args.base_url}/health", timeout=20)
    health.raise_for_status()

    reset = requests.post(f"{args.base_url}/reset", timeout=20)
    reset.raise_for_status()
    reset_payload = reset.json()

    account_id = "11111111-1111-1111-1111-111111111111"
    step1 = requests.post(
        f"{args.base_url}/step",
        json={"tool": "trace_fund_flow", "params": {"account_id": account_id, "depth": 3}},
        timeout=20,
    )
    step1.raise_for_status()

    txs = step1.json().get("observation", {}).get("recent_transactions", [])
    if not txs:
        raise RuntimeError("No transactions found after reset")

    tx_id = txs[0]["tx_id"]
    step2 = requests.post(
        f"{args.base_url}/step",
        json={
            "tool": "flag_fraud",
            "params": {
                "transaction_id": tx_id,
                "violation_code": "AML-01",
                "confidence": 0.8,
            },
        },
        timeout=20,
    )
    step2.raise_for_status()

    output = {
        "health": health.json(),
        "episode_id": reset_payload.get("episode_id"),
        "trace_step": step1.json().get("info", {}),
        "flag_step": step2.json().get("info", {}),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
