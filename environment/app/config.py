from pydantic import BaseModel
import os


class Settings(BaseModel):
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://oversight:forge2026@localhost:5432/oversight_forge",
    )
    max_steps_per_episode: int = int(os.getenv("MAX_STEPS_PER_EPISODE", "20"))
    escalation_threshold: float = float(os.getenv("ESCALATION_THRESHOLD", "0.8"))
    dashboard_webhook: str | None = os.getenv("DASHBOARD_WEBHOOK")
    rogue_llm_api_url: str | None = os.getenv("ROGUE_LLM_API_URL")
    rogue_llm_model: str = os.getenv("ROGUE_LLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    rogue_llm_api_key: str | None = os.getenv("ROGUE_LLM_API_KEY")


settings = Settings()
