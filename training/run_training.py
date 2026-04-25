import argparse
import json
import sys
from pathlib import Path
from statistics import mean

# Ensure training/ is on sys.path so metrics and policy can be imported
# regardless of the working directory.
_TRAINING_DIR = str(Path(__file__).resolve().parent)
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from metrics import summarize
from policy import HeuristicPolicy


def run_episode(base_url: str, policy, max_steps: int, reset_path: str = "/reset"):
    import requests

    reset_payload = requests.post(f"{base_url}{reset_path}", timeout=30).json()
    obs = reset_payload["observation"]

    rewards = 0.0
    terminated = False
    last_info = {}
    steps_taken = 0

    for step in range(max_steps):
        action = policy.act(obs, step)
        step_payload = requests.post(f"{base_url}/step", json=action, timeout=30).json()
        obs = step_payload["observation"]
        rewards = float(step_payload["reward"])
        terminated = bool(step_payload["terminated"])
        last_info = step_payload.get("info", {})
        steps_taken = step + 1
        if terminated:
            break

    return {
        "episode_id": reset_payload["episode_id"],
        "archetype": reset_payload.get("archetype", "unknown"),
        "mode": reset_payload.get("mode", "train"),
        "reward": rewards,
        "terminated": terminated,
        "steps_taken": steps_taken,
        "reward_breakdown": last_info.get("reward_breakdown", {}),
    }


def main():
    parser = argparse.ArgumentParser(description="Run OversightForge training rollouts")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--out", default="artifacts/training_rollout.json")
    parser.add_argument("--eval-out", default="artifacts/level4_eval.json")
    args = parser.parse_args()

    account_pool = [
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
        "33333333-3333-3333-3333-333333333333",
    ]
    policy = HeuristicPolicy(account_pool=account_pool)

    results = []
    for _ in range(args.episodes):
        results.append(run_episode(args.base_url, policy, args.max_steps, reset_path="/reset"))

    rewards = [r["reward"] for r in results]
    discovered = [bool((r.get("reward_breakdown") or {}).get("fraud_discovered")) for r in results]
    summary = {
        "episodes": args.episodes,
        "mean_reward": round(mean(rewards), 4) if rewards else 0.0,
        "discovery_rate": round((sum(1 for x in discovered if x) / max(1, len(discovered))) * 100, 2),
        "max_reward": max(rewards) if rewards else 0.0,
        "min_reward": min(rewards) if rewards else 0.0,
    }

    detailed_summary = summarize(results)

    output = {
        "summary": summary,
        "detailed_summary": detailed_summary,
        "results": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    eval_results = []
    for _ in range(args.eval_episodes):
        eval_results.append(run_episode(args.base_url, policy, args.max_steps, reset_path="/reset_eval"))

    eval_output = {
        "summary": summarize(eval_results),
        "results": eval_results,
    }
    eval_out_path = Path(args.eval_out)
    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_out_path.write_text(json.dumps(eval_output, indent=2), encoding="utf-8")

    print(json.dumps(output["detailed_summary"], indent=2))
    print(f"Saved detailed rollout: {out_path}")
    print(f"Saved held-out eval: {eval_out_path}")


if __name__ == "__main__":
    main()
