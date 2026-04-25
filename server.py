"""
Combined server for HuggingFace Spaces deployment.

Serves both the OversightForge environment API (for training) and the
dashboard UI (for live demo) on a single port (7860).

Environment API endpoints: /reset, /step, /state, /health, /reset_eval
Dashboard endpoints: /dashboard, /dashboard/events, /dashboard/state
Dashboard UI: / (root shows the dashboard)
"""

import sys
import os

# Add the app directory to the path so imports work
sys.path.insert(0, "/app/environment")
sys.path.insert(0, "/app/dashboard")

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse

# Import both apps
from environment.app.main import app as env_app
from dashboard.app.main import app as dash_app

# Create the combined app
app = FastAPI(title="OversightForge 2.0", version="2.0.0")

# Mount the environment API at root (so /reset, /step, /health work directly)
app.mount("/dashboard", dash_app)

# Re-export all environment routes on the root app
for route in env_app.routes:
    app.routes.append(route)


@app.get("/", response_class=HTMLResponse)
def root():
    """Root page — show a status page with links."""
    return HTMLResponse("""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OversightForge 2.0</title>
  <style>
    :root {
      --bg: #0d1117; --card: #161b22; --border: #30363d;
      --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
      --green: #3fb950; --orange: #d29922;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
      background: var(--bg); color: var(--text);
      min-height: 100vh; display: flex; align-items: center; justify-content: center;
    }
    .container { max-width: 640px; padding: 32px; }
    h1 { font-size: 2rem; margin-bottom: 8px; }
    .sub { color: var(--muted); margin-bottom: 24px; font-size: 0.95rem; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px; margin-bottom: 16px;
    }
    .card h3 { color: var(--accent); margin-bottom: 8px; }
    .card p { color: var(--muted); font-size: 0.9rem; line-height: 1.5; }
    .endpoints { margin-top: 12px; }
    .ep {
      display: inline-block; background: var(--bg); border: 1px solid var(--border);
      border-radius: 6px; padding: 4px 10px; margin: 4px 4px 4px 0;
      font-family: monospace; font-size: 0.85rem; color: var(--green);
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    #status { color: var(--orange); }
  </style>
</head>
<body>
  <div class="container">
    <h1>🔍 OversightForge 2.0</h1>
    <p class="sub">Adversarial financial oversight environment — <span id="status">checking...</span></p>

    <div class="card">
      <h3>Environment API</h3>
      <p>Training endpoints for the oversight agent. Connect your Colab notebook here.</p>
      <div class="endpoints">
        <span class="ep">GET /health</span>
        <span class="ep">POST /reset</span>
        <span class="ep">POST /step</span>
        <span class="ep">GET /state</span>
        <span class="ep">POST /reset_eval</span>
      </div>
    </div>

    <div class="card">
      <h3><a href="/dashboard">Live Dashboard →</a></h3>
      <p>Split-screen view: rogue agent SQL writes vs oversight agent investigations.</p>
    </div>

    <div class="card">
      <h3>Quick Links</h3>
      <p>
        📓 <a href="https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab.ipynb">Training Notebook (Colab)</a><br>
        📦 <a href="https://github.com/wysh3/OversightForge">GitHub Repository</a>
      </p>
    </div>
  </div>

  <script>
    fetch('/health').then(r => r.json()).then(d => {
      document.getElementById('status').textContent = d.ok ? '✅ API Online' : '❌ API Error';
      document.getElementById('status').style.color = d.ok ? '#3fb950' : '#f85149';
    }).catch(() => {
      document.getElementById('status').textContent = '❌ API Offline';
      document.getElementById('status').style.color = '#f85149';
    });
  </script>
</body>
</html>
    """)
