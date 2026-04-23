from typing import Any
import requests

from .config import settings


def publish_event(event_type: str, data: dict[str, Any]) -> None:
    if not settings.dashboard_webhook:
        return

    try:
        requests.post(
            settings.dashboard_webhook,
            json={"type": event_type, "data": data},
            timeout=0.5,
        )
    except Exception:
        # Dashboard delivery failures should never break training episodes.
        return
