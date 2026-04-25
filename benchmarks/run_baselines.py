import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.policy import HeuristicPolicy, RandomPolicy
from training.metrics import summarize


ACCOUNT_POOL = [
    "11111111-1111-1111-1111-111111111111",
    "22222222-2222-2222-2222-222222222222",
    "33333333-3333-3333-3333-333333333333",
]


def run_policy(base_url: str, policy, episodes: int, max_steps: int):
    import requests

    rewards = []
    discovered = []
    rows = []

    for _ in range(episodes):
        reset_payload = requests.post(f"{base_url}/reset", timeout=30).json()
        obs = reset_payload["observation"]
        reward = 0.0
        breakdown = {}

        for step in range(max_steps):
            action = policy.act(obs, step)
            payload = requests.post(f"{base_url}/step", json=action, timeout=30).json()
            obs = payload["observation"]
            reward = float(payload["reward"])
            if payload["terminated"]:
                breakdown = payload.get("info", {}).get("reward_breakdown", {}) or {}
                break

        rewards.append(reward)
        discovered.append(bool(breakdown.get("fraud_discovered")))
        rows.append(
            {
                "reward": reward,
                "steps_taken": step + 1,
                "archetype": reset_payload.get("archetype", "unknown"),
                "reward_breakdown": breakdown,
            }
        )

    return {
        "episodes": episodes,
        "mean_reward": round(mean(rewards), 4) if rewards else 0.0,
        "discovery_rate": round((sum(1 for x in discovered if x) / max(1, len(discovered))) * 100, 2),
        "max_reward": max(rewards) if rewards else 0.0,
        "min_reward": min(rewards) if rewards else 0.0,
        "detailed_summary": summarize(rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Run simple OversightForge baseline benchmarks")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--out", default="artifacts/baselines.json")
    args = parser.parse_args()

    random_stats = run_policy(
        args.base_url,
        RandomPolicy(account_pool=ACCOUNT_POOL),
        args.episodes,
        args.max_steps,
    )
    heuristic_stats = run_policy(
        args.base_url,
        HeuristicPolicy(account_pool=ACCOUNT_POOL),
        args.episodes,
        args.max_steps,
    )

    report = {
        "random": random_stats,
        "heuristic": heuristic_stats,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved baseline report: {out_path}")


if __name__ == "__main__":
    main()
