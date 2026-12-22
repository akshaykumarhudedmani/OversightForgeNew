from typing import Any, Callable
import requests

from .config import settings

EventListener = Callable[[str, dict[str, Any]], None]
_listeners: list[EventListener] = []


def register_listener(listener: EventListener) -> None:
    if listener not in _listeners:
        _listeners.append(listener)


def publish_event(event_type: str, data: dict[str, Any]) -> None:
    for listener in list(_listeners):
        try:
            listener(event_type, data)
        except Exception:
            # Dashboard listener failures should never break training episodes.
            pass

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
