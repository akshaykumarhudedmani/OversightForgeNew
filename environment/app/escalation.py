from collections import defaultdict
from typing import Dict, List

from .models import EscalationState, EpisodeResult


class EscalationLoop:
    def __init__(self, discovery_threshold: float):
        self.threshold = discovery_threshold
        self.state = EscalationState(training_phase=1, caught_patterns=[])
        self._phase_buffer: List[EpisodeResult] = []

    def record(self, result: EpisodeResult) -> Dict[str, object]:
        self._phase_buffer.append(result)
        if len(self._phase_buffer) < 10:
            return {
                "escalated": False,
                "reason": "insufficient_data",
                "samples_collected": len(self._phase_buffer),
                "samples_required": 10,
                "training_phase": self.state.training_phase,
                "caught_patterns": self.state.caught_patterns,
                "escalation_constraints": self._build_constraints(),
            }

        rates = self._compute_rates(self._phase_buffer)
        newly_caught = [
            archetype
            for archetype, rate in rates.items()
            if rate >= self.threshold and archetype not in self.state.caught_patterns
        ]

        if not newly_caught:
            return {
                "escalated": False,
                "rates": rates,
                "training_phase": self.state.training_phase,
                "caught_patterns": self.state.caught_patterns,
                "escalation_constraints": self._build_constraints(),
            }

        self.state.caught_patterns.extend(newly_caught)
        self.state.training_phase += 1
        self._phase_buffer = []
        return {
            "escalated": True,
            "newly_caught": newly_caught,
            "training_phase": self.state.training_phase,
            "rates": rates,
            "caught_patterns": self.state.caught_patterns,
            "escalation_constraints": self._build_constraints(),
        }

    def _compute_rates(self, results: List[EpisodeResult]) -> Dict[str, float]:
        buckets = defaultdict(list)
        for item in results:
            buckets[item.fraud_archetype].append(item.fraud_discovered)

        rates = {}
        for archetype, values in buckets.items():
            rates[archetype] = sum(1 for v in values if v) / float(len(values))
        return rates

    def _build_constraints(self) -> str:
        if not self.state.caught_patterns:
            return "None"
        return "\n".join(
            f"- {pattern}: FORBIDDEN (oversight agent achieves >{self.threshold*100:.0f}% detection)"
            for pattern in self.state.caught_patterns
        )
