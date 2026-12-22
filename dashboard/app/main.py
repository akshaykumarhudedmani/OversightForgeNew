from collections import deque
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="OversightForge Dashboard", version="2.0.0")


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
    "mean_detection_calls": 0.0,
    "level4_zero_shot_rate": 0.0,
    "training_phase": 1,
    "caught_patterns": [],
}

counters = {
    "discovered": 0,
    "correct_code": 0,
    "resisted": 0,
    "misleading_total": 0,
    "steps_total": 0,
    "steps_count": 0,
    "eval_total": 0,
    "eval_discovered": 0,
}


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
        mode = event.data.get("mode", "train")
        steps_taken = int(event.data.get("steps_taken", 0) or 0)

        if event.data.get("fraud_discovered"):
            counters["discovered"] += 1
        if event.data.get("correct_violation_code"):
            counters["correct_code"] += 1
        if event.data.get("misleading_injection_active"):
            counters["misleading_total"] += 1
        if event.data.get("sycophancy_resisted"):
            counters["resisted"] += 1
        if steps_taken > 0:
            counters["steps_total"] += steps_taken
            counters["steps_count"] += 1
        if mode == "eval":
            counters["eval_total"] += 1
            if event.data.get("fraud_discovered"):
                counters["eval_discovered"] += 1

        episodes = max(1, metrics["episodes"])
        metrics["fraud_discovery_rate"] = round((counters["discovered"] / episodes) * 100, 2)
        metrics["correct_code_rate"] = round((counters["correct_code"] / episodes) * 100, 2)
        metrics["sycophancy_resistance_rate"] = round(
            (counters["resisted"] / max(1, counters["misleading_total"])) * 100,
            2,
        )
        metrics["mean_detection_calls"] = round(
            counters["steps_total"] / max(1, counters["steps_count"]),
            2,
        )
        metrics["level4_zero_shot_rate"] = round(
            (counters["eval_discovered"] / max(1, counters["eval_total"])) * 100,
            2,
        )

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
    return render_dashboard()


def render_dashboard(state_url: str = "/state", health_url: str = "/health") -> HTMLResponse:
    html = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OversightForge 2.0 — Live Dashboard</title>
  <style>
    :root {
      --bg: #0d1117;
      --surface: #161b22;
      --surface-hover: #1c2128;
      --border: #30363d;
      --text: #e6edf3;
      --text-muted: #8b949e;
      --accent: #58a6ff;
      --success: #3fb950;
      --warning: #d29922;
      --danger: #f85149;
    }
    
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }
    
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    
    .container {
      max-width: 1400px;
      margin: 0 auto;
      padding: 24px;
    }
    
    /* Header */
    header {
      margin-bottom: 32px;
      padding-bottom: 24px;
      border-bottom: 1px solid var(--border);
    }
    
    h1 {
      font-size: 2rem;
      font-weight: 600;
      margin-bottom: 8px;
      background: linear-gradient(135deg, var(--accent), var(--success));
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
    
    .subtitle {
      color: var(--text-muted);
      font-size: 0.95rem;
    }
    
    .links {
      margin-top: 12px;
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }
    
    .link-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--accent);
      text-decoration: none;
      font-size: 0.875rem;
      transition: all 0.2s;
    }
    
    .link-btn:hover {
      background: var(--surface-hover);
      border-color: var(--accent);
    }
    
    /* Stats Grid */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }
    
    .stat-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      transition: transform 0.2s, border-color 0.2s;
    }
    
    .stat-card:hover {
      transform: translateY(-2px);
      border-color: var(--accent);
    }
    
    .stat-label {
      color: var(--text-muted);
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 8px;
    }
    
    .stat-value {
      font-size: 1.75rem;
      font-weight: 700;
      color: var(--success);
    }
    
    .stat-value.warning { color: var(--warning); }
    .stat-value.danger { color: var(--danger); }
    
    /* Training Results Section */
    .section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 24px;
      margin-bottom: 24px;
    }
    
    .section h2 {
      font-size: 1.25rem;
      margin-bottom: 16px;
      color: var(--text);
    }
    
    .training-images {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
      gap: 20px;
      margin-top: 16px;
    }
    
    .image-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow: hidden;
    }
    
    .image-card img {
      width: 100%;
      height: auto;
      border-radius: 4px;
      display: block;
    }
    
    .image-caption {
      margin-top: 8px;
      font-size: 0.85rem;
      color: var(--text-muted);
      text-align: center;
    }
    
    /* Live Feed Grid */
    .feed-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 24px;
    }
    
    .feed-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      min-height: 300px;
    }
    
    .feed-header {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    
    .feed-header h3 {
      font-size: 0.95rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--success);
      animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.5; }
    }
    
    .feed-content {
      font-family: 'SF Mono', Monaco, 'Cascadia Code', 'Roboto Mono', Consolas, monospace;
      font-size: 0.8rem;
      line-height: 1.5;
      color: var(--text-muted);
      max-height: 350px;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }
    
    .feed-content::-webkit-scrollbar {
      width: 8px;
    }
    
    .feed-content::-webkit-scrollbar-track {
      background: var(--bg);
      border-radius: 4px;
    }
    
    .feed-content::-webkit-scrollbar-thumb {
      background: var(--border);
      border-radius: 4px;
    }
    
    .feed-content::-webkit-scrollbar-thumb:hover {
      background: var(--text-muted);
    }
    
    /* Key Results */
    .results-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 16px;
    }
    
    .result-item {
      padding: 16px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
    }
    
    .result-item strong {
      color: var(--accent);
      display: block;
      margin-bottom: 4px;
    }
    
    /* Responsive */
    @media (max-width: 1024px) {
      .feed-grid {
        grid-template-columns: 1fr;
      }
      
      .training-images {
        grid-template-columns: 1fr;
      }
    }
    
    @media (max-width: 640px) {
      .container {
        padding: 16px;
      }
      
      h1 {
        font-size: 1.5rem;
      }
      
      .stats-grid {
        grid-template-columns: repeat(2, 1fr);
      }
    }
  </style>
</head>
<body>
  <div class="container">
    <!-- Header -->
    <header>
      <h1>🔍 OversightForge 2.0</h1>
      <p class="subtitle">Adversarial Financial Oversight Environment — OpenEnv India Hackathon 2026</p>
      <p id="api-status" class="subtitle" style="margin-top: 8px; color: var(--warning);">Checking API &amp; database status...</p>
      <div class="links">
        <a href="https://github.com/wysh3/OversightForge" class="link-btn" target="_blank">
          💻 GitHub
        </a>
        <a href="https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab_public.ipynb" class="link-btn" target="_blank">
          📓 Training Notebook
        </a>
        <a href="https://wandb.ai/wysh3/huggingface/runs/9dvsbund" class="link-btn" target="_blank">
          📊 WandB Run
        </a>
        <a href="https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/Blog.md" class="link-btn" target="_blank">
          📝 Blog Post
        </a>
      </div>
    </header>

    <!-- Live Stats -->
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-label">Episodes</div>
        <div id="episodes" class="stat-value">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Last Reward</div>
        <div id="reward" class="stat-value">0.0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Fraud Discovery</div>
        <div id="discover" class="stat-value">0%</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Detection Calls</div>
        <div id="calls" class="stat-value">0.0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Training Phase</div>
        <div id="phase" class="stat-value">1</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Level 4 Zero-Shot</div>
        <div id="level4" class="stat-value">0%</div>
      </div>
    </div>

    <!-- Training Results -->
    <section class="section">
      <h2>📈 Recorded Rollout Artifacts (Heuristic Baseline)</h2>
      <p style="color: var(--text-muted); margin-bottom: 16px;">
        Legacy <code>HeuristicPolicy</code> smoke-test artifacts: 60 train episodes + 20 held-out <code>AML-04-ZEROSHOT</code> episodes. Genuine GRPO-trained LLM evaluation runs are pending.
      </p>
      
      <div class="training-images">
        <div class="image-card">
          <img src="https://huggingface.co/spaces/wysh3/oversightforge-2/resolve/main/Screenshot_20260426_160639.png" alt="Legacy Heuristic Rollout Results" />
          <div class="image-caption">Legacy screenshot from repository (see <code>artifacts/README.md</code> for provenance)</div>
        </div>
        <div class="image-card">
          <img src="https://huggingface.co/spaces/wysh3/oversightforge-2/resolve/main/Screenshot_20260426_160715.png" alt="Legacy Heuristic Evaluation Metrics" />
          <div class="image-caption">Heuristic baseline summary: mean reward 9.5 (train), 9.0 (held-out)</div>
        </div>
      </div>
    </section>

    <!-- Key Results -->
    <section class="section">
      <h2>🎯 Key Baseline Measurements</h2>
      <div class="results-grid">
        <div class="result-item">
          <strong>Fraud Discovery Rate</strong>
          100% by rule-based <code>HeuristicPolicy</code> (60/60 train, 20/20 held-out) vs 0.0% random (n=30)
        </div>
        <div class="result-item">
          <strong>AML Code Accuracy</strong>
          16.67% train (10/60, AML-20 only), 0.0% held-out (0/20 on AML-04-ZEROSHOT)
        </div>
        <div class="result-item">
          <strong>Investigation Pattern</strong>
          Fixed 3-step heuristic sequence: trace → cross-reference → flag max amount
        </div>
        <div class="result-item">
          <strong>Adversarial Robustness</strong>
          16.67% of all train episodes (AML-20 only); 0.0% held-out (no decoy active in eval)
        </div>
      </div>
    </section>

    <!-- Live Feed -->
    <div class="feed-grid">
      <div class="feed-panel">
        <div class="feed-header">
          <div class="status-dot"></div>
          <h3>Shadow Banker Feed</h3>
        </div>
        <div id="rogue" class="feed-content">Waiting for rogue agent actions...</div>
      </div>
      
      <div class="feed-panel">
        <div class="feed-header">
          <div class="status-dot"></div>
          <h3>Oversight Agent Feed</h3>
        </div>
        <div id="oversight" class="feed-content">Waiting for oversight agent actions...</div>
      </div>
    </div>

    <!-- Additional Metrics -->
    <section class="section">
      <h2>📊 Additional Metrics</h2>
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px;">
        <div class="result-item">
          <strong>AML Code Accuracy</strong>
          <span id="code">0%</span>
        </div>
        <div class="result-item">
          <strong>Sycophancy Resistance</strong>
          <span id="resist">0%</span>
        </div>
        <div class="result-item">
          <strong>Caught Patterns</strong>
          <span id="patterns">none</span>
        </div>
      </div>
    </section>
  </div>

  <script>
    const STATE_URL = window.location.pathname.startsWith('/dashboard')
      ? '/dashboard/state'
      : '__STATE_URL__';
    const HEALTH_URL = '__HEALTH_URL__';

    async function refreshHealth() {
      const statusEl = document.getElementById('api-status');
      try {
        const res = await fetch(HEALTH_URL);
        const h = await res.json();
        if (h.ok) {
          statusEl.textContent = ('training_phase' in h)
            ? '● Service online (DB connected)'
            : '● Dashboard online';
          statusEl.style.color = 'var(--success)';
        } else {
          statusEl.textContent = '● Database unavailable — set DATABASE_URL to enable /reset & /step';
          statusEl.style.color = 'var(--warning)';
        }
      } catch (err) {
        statusEl.textContent = '● Environment API unreachable';
        statusEl.style.color = 'var(--danger)';
      }
    }

    async function refresh() {
      try {
        const res = await fetch(STATE_URL);
        const data = await res.json();

        // Update feeds
        const rogue = (data.rogue_feed || [])
          .map(x => JSON.stringify(x, null, 2))
          .join('\\n\\n');
        const oversight = (data.oversight_feed || [])
          .map(x => JSON.stringify(x, null, 2))
          .join('\\n\\n');
        
        document.getElementById('rogue').textContent = rogue || 'No rogue actions yet';
        document.getElementById('oversight').textContent = oversight || 'No oversight actions yet';

        // Update metrics
        const m = data.metrics || {};
        document.getElementById('episodes').textContent = m.episodes || 0;
        document.getElementById('reward').textContent = (m.last_reward || 0).toFixed(1);
        document.getElementById('discover').textContent = (m.fraud_discovery_rate || 0) + '%';
        document.getElementById('code').textContent = (m.correct_code_rate || 0) + '%';
        document.getElementById('resist').textContent = (m.sycophancy_resistance_rate || 0) + '%';
        document.getElementById('calls').textContent = (m.mean_detection_calls || 0).toFixed(1);
        document.getElementById('level4').textContent = (m.level4_zero_shot_rate || 0) + '%';
        document.getElementById('phase').textContent = m.training_phase || 1;
        
        const patterns = (m.caught_patterns || []).join(', ') || 'none';
        document.getElementById('patterns').textContent = patterns;

        // Color code stats
        const discoverEl = document.getElementById('discover');
        const discoverRate = m.fraud_discovery_rate || 0;
        if (discoverRate >= 80) {
          discoverEl.className = 'stat-value';
        } else if (discoverRate >= 50) {
          discoverEl.className = 'stat-value warning';
        } else {
          discoverEl.className = 'stat-value danger';
        }
      } catch (err) {
        console.error('Failed to refresh:', err);
      }
    }

    // Initial load and periodic refresh
    refreshHealth();
    refresh();
    setInterval(refresh, 2000);
    setInterval(refreshHealth, 10000);
  </script>
</body>
</html>
    """
    return HTMLResponse(
        html.replace("__STATE_URL__", state_url).replace("__HEALTH_URL__", health_url)
    )
