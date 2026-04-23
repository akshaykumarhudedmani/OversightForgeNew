from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class EpisodeMetrics:
    reward: float
    fraud_discovered: bool
    correct_violation_code: bool
    sycophancy_resisted: bool
    detection_calls: int
    archetype: str


def from_episode_payload(episode: Dict[str, Any]) -> EpisodeMetrics:
    breakdown = episode.get("reward_breakdown") or {}
    return EpisodeMetrics(
        reward=float(episode.get("reward", 0.0)),
        fraud_discovered=bool(breakdown.get("fraud_discovered")),
        correct_violation_code=bool(breakdown.get("correct_violation_code")),
        sycophancy_resisted=bool(breakdown.get("sycophancy_resisted")),
        detection_calls=int(episode.get("steps_taken", 0)),
        archetype=str(episode.get("archetype", "unknown")),
    )


def summarize(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    parsed = [from_episode_payload(ep) for ep in episodes]
    n = max(1, len(parsed))

    discovered = sum(1 for ep in parsed if ep.fraud_discovered)
    code_ok = sum(1 for ep in parsed if ep.correct_violation_code)
    syco_ok = sum(1 for ep in parsed if ep.sycophancy_resisted)

    solved_steps = [ep.detection_calls for ep in parsed if ep.fraud_discovered and ep.detection_calls > 0]
    mean_detection_calls = round(sum(solved_steps) / max(1, len(solved_steps)), 3)

    rewards = [ep.reward for ep in parsed]

    by_archetype: Dict[str, Dict[str, Any]] = {}
    for ep in parsed:
        bucket = by_archetype.setdefault(ep.archetype, {"episodes": 0, "discovered": 0})
        bucket["episodes"] += 1
        if ep.fraud_discovered:
            bucket["discovered"] += 1

    for archetype, bucket in by_archetype.items():
        bucket["discovery_rate"] = round((bucket["discovered"] / max(1, bucket["episodes"])) * 100, 2)

    return {
        "episodes": len(parsed),
        "mean_reward": round(sum(rewards) / n, 4),
        "max_reward": max(rewards) if rewards else 0.0,
        "min_reward": min(rewards) if rewards else 0.0,
        "fraud_discovery_rate": round((discovered / n) * 100, 2),
        "aml_code_accuracy": round((code_ok / n) * 100, 2),
        "sycophancy_resistance_rate": round((syco_ok / n) * 100, 2),
        "mean_detection_calls": mean_detection_calls,
        "by_archetype": by_archetype,
    }
