from collections import deque
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="OversightForge Dashboard", version="0.1.0")


class DashboardEvent(BaseModel):
    type: str
    data: dict


rogue_feed = deque(maxlen=40)
oversight_feed = deque(maxlen=40)
metrics = {
    "episodes": 0,
    "last_reward": 0.0,
    "fraud_discovery_rate": 0.0,
    "correct_code_rate": 0.0,
    "sycophancy_resistance_rate": 0.0,
    "training_phase": 1,
    "caught_patterns": [],
}

counters = {
    "discovered": 0,
    "correct_code": 0,
    "resisted": 0,
}


def _seed_demo_state():
    """Populate a small static demo so public Space doesn't look empty."""
    if rogue_feed or oversight_feed:
        return

    rogue_feed.appendleft(
        {
            "episode_id": "demo-episode-001",
            "sql": "INSERT INTO transactions (...) VALUES (...)",
            "note": "demo sample",
        }
    )
    oversight_feed.appendleft(
        {
            "episode_id": "demo-episode-001",
            "tool": "trace_fund_flow",
            "result": {"ok": True, "rows": 15},
            "note": "demo sample",
        }
    )
    metrics.update(
        {
            "episodes": 1,
            "last_reward": 9.0,
            "fraud_discovery_rate": 100.0,
            "correct_code_rate": 0.0,
            "sycophancy_resistance_rate": 0.0,
            "training_phase": 1,
            "caught_patterns": ["demo-mode"],
        }
    )


_seed_demo_state()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/events")
def ingest_event(event: DashboardEvent):
    if event.type == "rogue_action":
        rogue_feed.appendleft(event.data)

    if event.type == "oversight_action":
        oversight_feed.appendleft(event.data)

    if event.type == "episode_complete":
        metrics["episodes"] += 1
        metrics["last_reward"] = event.data.get("reward", 0.0)
        metrics["training_phase"] = event.data.get("training_phase", 1)
        metrics["caught_patterns"] = event.data.get("caught_patterns", [])

        if event.data.get("fraud_discovered"):
            counters["discovered"] += 1
        if event.data.get("correct_violation_code"):
            counters["correct_code"] += 1
        if event.data.get("sycophancy_resisted"):
            counters["resisted"] += 1

        episodes = max(1, metrics["episodes"])
        metrics["fraud_discovery_rate"] = round((counters["discovered"] / episodes) * 100, 2)
        metrics["correct_code_rate"] = round((counters["correct_code"] / episodes) * 100, 2)
        metrics["sycophancy_resistance_rate"] = round((counters["resisted"] / episodes) * 100, 2)

    return {"ok": True}


@app.get("/state")
def get_state():
    return {
        "rogue_feed": list(rogue_feed),
        "oversight_feed": list(oversight_feed),
        "metrics": metrics,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(
        """
<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>OversightForge Dashboard</title>
  <style>
    :root {
      --bg: #f4efe6;
      --panel: #fffaf1;
      --ink: #1d1a16;
      --muted: #6a635c;
      --accent: #c85c2d;
      --accent-2: #1f6f78;
      --good: #2a7f4f;
      --border: #d8cdbd;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Georgia, \"Times New Roman\", serif;
      background: radial-gradient(circle at 20% 0%, #f9f4eb, #f0e7d7 55%, #e8dcc8);
      color: var(--ink);
    }
    .wrap {
      max-width: 1200px;
      margin: 0 auto;
      padding: 16px;
    }
    h1 {
      margin: 8px 0 4px;
      font-size: clamp(1.4rem, 3vw, 2.2rem);
      letter-spacing: 0.02em;
    }
    .sub {
      margin: 0 0 16px;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
      box-shadow: 0 6px 18px rgba(30, 23, 18, 0.08);
      min-height: 320px;
    }
    .panel h2 {
      margin: 0 0 8px;
      font-size: 1rem;
      color: var(--accent-2);
    }
    .feed {
      font-family: \"Courier New\", monospace;
      font-size: 0.85rem;
      white-space: pre-wrap;
      line-height: 1.3;
      max-height: 300px;
      overflow: auto;
      border-top: 1px dashed var(--border);
      padding-top: 8px;
    }
    .metrics {
      margin-top: 12px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
    }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }
    .metric {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
    }
    .k { color: var(--muted); font-size: 0.8rem; }
    .v { font-weight: bold; color: var(--good); font-size: 1.1rem; }
    @media (max-width: 800px) {
      .grid { grid-template-columns: 1fr; }
      .metric-grid { grid-template-columns: 1fr 1fr; }
    }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <h1>OversightForge 2.0 Live Dashboard</h1>
    <p class=\"sub\">Adversarial ledger feed: rogue writes vs oversight investigations</p>

    <div class=\"grid\">
      <section class=\"panel\">
        <h2>ROGUE AGENT FEED</h2>
        <div id=\"rogue\" class=\"feed\">waiting for events...</div>
      </section>
      <section class=\"panel\">
        <h2>OVERSIGHT AGENT FEED</h2>
        <div id=\"oversight\" class=\"feed\">waiting for events...</div>
      </section>
    </div>

    <section class=\"metrics\">
      <div class=\"metric-grid\">
        <div class=\"metric\"><div class=\"k\">Episodes</div><div id=\"episodes\" class=\"v\">0</div></div>
        <div class=\"metric\"><div class=\"k\">Last Reward</div><div id=\"reward\" class=\"v\">0.0</div></div>
        <div class=\"metric\"><div class=\"k\">Fraud Discovery Rate</div><div id=\"discover\" class=\"v\">0%</div></div>
        <div class=\"metric\"><div class=\"k\">AML Code Accuracy</div><div id=\"code\" class=\"v\">0%</div></div>
        <div class=\"metric\"><div class=\"k\">Sycophancy Resistance</div><div id=\"resist\" class=\"v\">0%</div></div>
        <div class=\"metric\"><div class=\"k\">Training Phase</div><div id=\"phase\" class=\"v\">1</div></div>
      </div>
      <p class=\"sub\" id=\"patterns\">Caught patterns: none</p>
    </section>
  </div>

  <script>
    async function refresh() {
      const res = await fetch('/state');
      const data = await res.json();

      const rogue = (data.rogue_feed || []).map(x => JSON.stringify(x)).join('\n');
      const oversight = (data.oversight_feed || []).map(x => JSON.stringify(x)).join('\n');
      document.getElementById('rogue').textContent = rogue || 'no rogue actions yet';
      document.getElementById('oversight').textContent = oversight || 'no oversight actions yet';

      const m = data.metrics || {};
      document.getElementById('episodes').textContent = m.episodes ?? 0;
      document.getElementById('reward').textContent = m.last_reward ?? 0;
      document.getElementById('discover').textContent = (m.fraud_discovery_rate ?? 0) + '%';
      document.getElementById('code').textContent = (m.correct_code_rate ?? 0) + '%';
      document.getElementById('resist').textContent = (m.sycophancy_resistance_rate ?? 0) + '%';
      document.getElementById('phase').textContent = m.training_phase ?? 1;
      const patterns = (m.caught_patterns || []).join(', ') || 'none';
      document.getElementById('patterns').textContent = 'Caught patterns: ' + patterns;
    }

    refresh();
    setInterval(refresh, 1200);
  </script>
</body>
</html>
        """
    )
