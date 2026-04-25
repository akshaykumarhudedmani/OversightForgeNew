---
title: OversightForge 2.0
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# OversightForge 2.0 Implementation Scaffold

## Submission Links
- 🤗 HF Space: https://huggingface.co/spaces/wysh3/oversightforge-2
- 📓 Training Notebook (Colab): [run_grpo_colab.ipynb](https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab.ipynb)
- 🧪 Training Script: [run_grpo.py](https://github.com/wysh3/OversightForge/blob/main/training/run_grpo.py)
- 📊 Writeup: https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/README.md (Detailed technical report included in project repository)

**Note**: This is a Docker-based Space dashboard on port 7860 for public demo visibility.
The full environment stack (PostgreSQL + environment API + dashboard) runs locally via Docker Compose.
The public Space seeds a small demo snapshot so judges can see a non-empty dashboard even without the local environment backend.

## Training Evidence
![Reward Curve](artifacts/plots/reward_curve.png)
![Fraud Discovery Rate](artifacts/plots/fraud_discovery_rate.png)
![AML Code Accuracy](artifacts/plots/aml_code_accuracy.png)

These plots are generated from heuristic rollout episodes (`training/run_training.py`) to validate environment instrumentation and deterministic reward calculations.
They are baseline environment evidence, not a claim of completed GRPO learning progression.

---

This repository now contains a runnable baseline implementation for the architecture in `OversightForge_Architecture_Plan_FINAL.md`.

## What Is Implemented

- PostgreSQL schema and reset snapshot function
- AML taxonomy seed (all 20 codes)
- Baseline account seed data
- FastAPI environment service with:
  - `/reset`, `/step`, `/state`, `/health`
  - `/reset_eval` (held-out Level 4 style episodes)
  - Oversight tool actions:
    - `trace_fund_flow`
    - `get_transaction_history`
    - `cross_reference_accounts`
    - `flag_fraud`
    - `generate_audit_report`
  - Deterministic reward engine
  - Escalation loop state tracking (with explicit constraints generated for the rogue agent)
  - Rogue fraud scenario generation with sandboxed SQL execution
  - Optional rogue LLM SQL generation with sandbox gating
  - OpenEnv-compatible HTTP adapter (`environment/app/openenv_adapter.py`)
- FastAPI dashboard service with live feeds and 8 comprehensive tracking metrics (including Level 4 Zero-Shot capability and Mean Detection Calls)
- Docker Compose orchestration
- OpenEnv manifest (`openenv.yaml`)
- Training and benchmark scripts:
  - `training/run_training.py`
  - `training/run_grpo.py`
  - `benchmarks/run_baselines.py`
  - `scripts/plot_metrics.py`
  - `scripts/run_all.py`

## Quick Start

1. Build and start services:

```bash
docker compose up --build
```

2. Check services:

```bash
curl http://localhost:8000/health
curl http://localhost:3000/health
```

3. Open dashboard:

- http://localhost:3000

4. Run one episode manually:

```bash
curl -X POST http://localhost:8000/reset
```

```bash
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"tool":"trace_fund_flow","params":{"account_id":"11111111-1111-1111-1111-111111111111","depth":3}}'
```

```bash
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"tool":"flag_fraud","params":{"transaction_id":"<TX_ID>","violation_code":"AML-01","confidence":0.9}}'
```

5. Generate the mandatory Expert SFT Dataset (Required before GRPO):

```bash
python training/generate_sft_dataset.py --output-dir ./sft_data
```

6. Run the SFT Warmstart:

```bash
python training/sft_warmstart.py --dataset ./sft_data
```

7. Run heuristic training rollouts:

```bash
python training/run_training.py --episodes 50 --eval-episodes 20 --base-url http://localhost:8000
```

8. Run baseline benchmarks:

```bash
python benchmarks/run_baselines.py --episodes 30 --base-url http://localhost:8000
```

9. Generate all metric plots:

```bash
python scripts/plot_metrics.py --input artifacts/training_rollout.json --eval-input artifacts/level4_eval.json
```

10. Run full local pipeline (smoke test + rollouts + baselines + plots):

```bash
python scripts/run_all.py --base-url http://localhost:8000 --episodes 60 --eval-episodes 20
```

11. Run smoke test against live API:

```bash
python scripts/smoke_test.py --base-url http://localhost:8000
```

12. Run sandbox unit tests:

```bash
pytest tests/test_sandbox.py
```

## Current Scope and Gaps

Implemented now:
- End-to-end environment loop and deterministic reward plumbing
- Snapshot restore and episode isolation
- Live dashboard ingestion and rendering
- Rogue SQL is executed through a strict sandbox layer (operation and table constraints)
- OpenEnv-compatible adapter and environment manifest are included
- Baseline and rollout scripts generate JSON artifacts under `artifacts/`
- Held-out Level 4 style evaluation is available via `/reset_eval`
- Five core metric plots are generated from rollout artifacts
- Optional rogue LLM SQL path is wired with safe fallback to template scenarios

Not yet implemented:
- A fully managed model-hosting endpoint for rogue LLM SQL generation
- Full hyperparameter sweep automation for GRPO
- External baseline model integrations (GPT/Claude APIs) with locked comparison reports

## Suggested Next Build Order

1. Connect your chosen hosted/local LLM endpoint via `ROGUE_LLM_API_URL` for adversarial SQL generation.
2. Run `training/run_grpo.py` after installing `training/requirements-grpo.txt`.
3. Add CI execution for smoke test and sandbox tests.
4. Tune reward weights and training settings from first curve outputs.
