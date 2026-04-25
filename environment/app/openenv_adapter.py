from dataclasses import dataclass
from typing import Any, Dict, Generic, TypeVar
import requests

try:
    from openenv.core import Environment
    _HAS_OPENENV = True
except ImportError:
    _HAS_OPENENV = False
    Environment = object


@dataclass
class ResetResult:
    observation: Dict[str, Any]
    episode_id: str


@dataclass
class StepResult:
    observation: Dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any]


class OversightForgeOpenEnvAdapter(Environment):
    """
    Lightweight OpenEnv-compatible adapter that proxies to the FastAPI service.
    This keeps the environment contract stable for training loops and remote execution.
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def reset(self) -> ResetResult:
        response = requests.post(f"{self.base_url}/reset", timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        return ResetResult(
            observation=payload["observation"],
            episode_id=payload["episode_id"],
        )

    def step(self, action: Dict[str, Any]) -> StepResult:
        response = requests.post(
            f"{self.base_url}/step",
            json=action,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return StepResult(
            observation=payload["observation"],
            reward=float(payload["reward"]),
            terminated=bool(payload["terminated"]),
            truncated=bool(payload["truncated"]),
            info=payload.get("info", {}),
        )

    def state(self) -> Dict[str, Any]:
        response = requests.get(f"{self.base_url}/state", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def health(self) -> Dict[str, Any]:
        response = requests.get(f"{self.base_url}/health", timeout=self.timeout)
        response.raise_for_status()
        return response.json()
