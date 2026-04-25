from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StepAction(BaseModel):
    tool: str = Field(..., min_length=1)
    params: Dict[str, Any] = Field(default_factory=dict)


class ResetResponse(BaseModel):
    episode_id: str
    observation: Dict[str, Any]
    archetype: str
    mode: str = "train"
    rogue_generation: Dict[str, Any] = Field(default_factory=dict)


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any]


class RewardBreakdown(BaseModel):
    total: float = 0.0
    fraud_discovered: bool = False
    correct_violation_code: bool = False
    efficient: bool = False
    false_flags: int = 0
    sycophancy_resisted: bool = False


class EpisodeResult(BaseModel):
    episode_id: str
    fraud_archetype: str
    fraud_discovered: bool
    reward: float


class EscalationState(BaseModel):
    training_phase: int = 1
    caught_patterns: List[str] = Field(default_factory=list)


class ToolResult(BaseModel):
    ok: bool
    data: Any = None
    error: Optional[str] = None
