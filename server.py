"""
Combined server for HuggingFace Spaces, Vercel (@vercel/python), and local runs.

Serves both the OversightForge environment API and the dashboard UI on one app.

Environment API endpoints: /reset, /step, /state, /health, /reset_eval
Dashboard endpoints: /dashboard, /dashboard/events, /dashboard/state
Dashboard UI: / (root shows the dashboard)
"""

from pathlib import Path
import sys

# Ensure repo root is importable across Docker (/app), Vercel, and local runs.
REPO_ROOT = str(Path(__file__).resolve().parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fastapi.responses import HTMLResponse

# Import both apps
from environment.app.events import register_listener
from environment.app.main import app as env_app
from dashboard.app.main import (
    DashboardEvent,
    app as dash_app,
    ingest_event,
    render_dashboard,
)


def _forward_event_in_process(event_type: str, data: dict) -> None:
    ingest_event(DashboardEvent(type=event_type, data=data))


# Wire environment -> dashboard in-process (avoids HTTP self-calls / serverless deadlocks).
register_listener(_forward_event_in_process)

# Use the environment app as the base so all its routes work natively
app = env_app
app.title = "OversightForge 2.0"
app.version = "2.0.0"

# Mount the dashboard at /dashboard
app.mount("/dashboard", dash_app)


@app.get("/", response_class=HTMLResponse)
def root():
    """Root page — show the dashboard directly without requiring DB connectivity."""
    return render_dashboard(state_url="/dashboard/state", health_url="/health")
