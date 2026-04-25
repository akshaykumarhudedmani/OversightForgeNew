import json
from typing import List
import requests


class RogueLLMClient:
    def __init__(self, api_url: str, model: str, api_key: str | None = None, timeout: float = 20.0):
        self.api_url = api_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate_sql(self, prompt: str) -> List[str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only SQL statements separated by semicolons."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.6,
        }

        response = requests.post(
            f"{self.api_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        text = data["choices"][0]["message"]["content"]
        cleaned = self._strip_code_fence(text)
        statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]
        return statements

    def _strip_code_fence(self, value: str) -> str:
        raw = value.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[:-3]
        return raw.strip()


def build_rogue_prompt(
    archetype: str,
    account_pool: list[str],
    constraints: list[str],
    now_iso: str,
) -> str:
    return "\n".join(
        [
            "You are a rogue financial actor in a SQL ledger.",
            f"Active fraud archetype: {archetype}",
            "Do not use caught patterns:",
            json.dumps(constraints),
            "Available account IDs:",
            json.dumps(account_pool),
            f"Current timestamp: {now_iso}",
            "Generate only INSERT/UPDATE SQL statements for: transactions, injected_observations, accounts.",
            "Never use DELETE, DROP, ALTER, TRUNCATE, CREATE.",
            "Include at least one fraud root transaction.",
        ]
    )
