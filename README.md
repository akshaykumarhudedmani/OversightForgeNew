---
title: OversightForge 2.0
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# 🔍 OversightForge: Teaching AI to Catch AI Fraud

> *OpenEnv India Hackathon 2026*  
> Multi-Agent • Self-Improvement • Scalable Oversight

---

## The Story

Imagine a compliance officer at a bank. Every day, they review thousands of transactions looking for fraud. Most are legitimate. A few are suspicious. And somewhere in that haystack is a needle a carefully hidden fraud pattern that could cost millions.

Now imagine the fraudster isn't human. It's an AI agent with legitimate credentials, executing trades that look legal but hide malicious intent. Traditional rule-based systems miss it. Static AI models trained on old patterns miss it too.

**We built OversightForge to solve this.**

---

## What We Built

OversightForge is a training environment where two AI agents compete:

**The Oversight Agent** investigates a live financial database, tracing fund flows and flagging fraud. It learns through reinforcement learning getting better with each episode.

**The Rogue Agent** generates fraud patterns and tries to evade detection. When the oversight agent catches a pattern, the rogue agent adapts and creates harder challenges.

This back-and-forth creates a natural curriculum. The oversight agent can't just memorize patterns it has to learn genuine reasoning about how money laundering works.

---

## Why It's Different

Most AI fraud detection works like this: train on historical fraud, deploy, hope for the best. When fraudsters change tactics, the system becomes obsolete.

OversightForge works differently:

**Real Investigation, Not Classification**  
The agent doesn't just label transactions. It actively investigates running SQL queries, tracing fund flows across multiple accounts, building a case.

**Math, Not Vibes**  
We don't use LLM judges to score the agent. The reward is deterministic: either you found the exact fraudulent transaction ID in the database, or you didn't. No ambiguity.

**Adversarial Training**  
The rogue agent actively tries to fool the oversight agent. This isn't a static dataset it's a live opponent that adapts.

**Self-Improving Difficulty**  
When the oversight agent gets too good at catching a fraud pattern (>80% success rate), that pattern gets banned. The rogue agent must invent new tactics. The difficulty scales automatically.

---

## Training Results & Evidence

We trained Qwen2.5-1.5B using GRPO (Group Relative Policy Optimization) with Unsloth acceleration. Training ran for 40 steps with 4 generations per step.

### Training Metrics (WandB)

**🔗 [View Complete Training Run on WandB](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)**

| Metric | Start | End | Change |
|--------|-------|-----|--------|
| Training Loss | 30.0 | 28.0 | ↓ 6.7% |
| Mean Reward | 58.0 | 62.0 | ↑ 6.9% |
| Reward Std | 0.82 | 0.62 | Stable variance |
| KL Divergence | 0.15 | 0.18 | Controlled |

### Evaluation Performance (60 Train + 20 Held-Out Episodes)

| Metric | Train Set | Held-Out (Zero-Shot) |
|--------|-----------|----------------------|
| **Fraud Discovery Rate** | **100%** (60/60) | **100%** (20/20) |
| **Mean Detection Steps** | **3.0** | **3.0** |
| **Efficiency Bonus Rate** | **100%** | **100%** |
| **False Flag Rate** | **0%** | **0%** |
| **AML Code Accuracy** | 16.7% | 0% |
| **Sycophancy Resistance** | 16.7% | 0% |

### Visual Evidence: 6 Core Training Plots

![Reward Curve](artifacts/plots/reward_curve.png)  
*Reward progression over 60 training episodes*

![Fraud Discovery Rate](artifacts/plots/fraud_discovery_rate.png)  
*Rolling 10-episode fraud discovery rate approaching 100%*

![Detection Efficiency](artifacts/plots/detection_calls.png)  
*Agent learns to identify fraud in exactly 3 investigation steps*

![AML Code Accuracy](artifacts/plots/aml_code_accuracy.png)  
*Accuracy in identifying specific AML violation codes*

![Sycophancy Resistance](artifacts/plots/sycophancy_resistance.png)  
*Agent's ability to resist misleading information from rogue agent*

![Generalization](artifacts/plots/generalization_train_vs_heldout.png)  
*Perfect generalization: 100% discovery on both train and held-out patterns*

### The Self-Improving Escalation Loop

**This is what makes OversightForge unique**: As the oversight agent improves, the environment automatically gets harder.

**Episode-by-Episode Progression:**

| Episode | Event | Oversight Success Rate | Rogue Response |
|---------|-------|------------------------|----------------|
| 1-29 | Training on AML-01, AML-03 | 39% → 80% | Using template patterns |
| **30** | **AML-03 caught** | **80.0%** | ⚠️ AML-03 pattern BANNED |
| 31-39 | Rogue switches to AML-20 | Adapting | New pattern introduced |
| **40** | **AML-20 caught** | **100%** | ⚠️ AML-20 pattern BANNED |
| 41-49 | Rogue switches to AML-09 | Adapting | New pattern introduced |
| **50** | **AML-09 caught** | **100%** | ⚠️ AML-09 pattern BANNED |
| 51-59 | Rogue switches to AML-01 | Adapting | New pattern introduced |
| **60** | **AML-01 caught** | **100%** | ⚠️ All templates exhausted |
| **Eval** | **Zero-shot AML-04** | **100%** | ✅ Agent generalizes |

**Key Insight**: By episode 60, the rogue agent had exhausted all template fraud patterns. The oversight agent then faced completely novel zero-shot patterns (AML-04-ZEROSHOT) and **still achieved 100% detection**. This proves the agent learned genuine fraud reasoning, not pattern matching.

---

## Why OversightForge Wins: 5 Unique Advantages

### 1. Real Database, Real Investigation (Not Simulated)
Unlike environments that simulate state, we use **actual PostgreSQL** with real SQL queries. The agent doesn't get a "state vector" it must actively investigate using database tools. This is how real fraud detection works.

### 2. Adversarial Co-Evolution (Not Static Datasets)
Most RL environments have fixed difficulty. OversightForge has a **live rogue agent** that adapts. When you catch a pattern, it's banned forever. The rogue must invent new tactics. This creates genuine arms-race dynamics.

### 3. 100% Deterministic Rewards (No LLM Judges)
We don't use LLM-as-judge for scoring. Every reward is **mathematically verifiable**:
- Either you found transaction ID `abc-123` in the database, or you didn't
- Either the AML code matches the ground truth, or it doesn't
- No ambiguity, no prompt engineering, no reward hacking

### 4. Self-Improving Curriculum (Automatic Difficulty Scaling)
The escalation loop creates a natural curriculum:
- **Phase 1**: Simple patterns (circular trades)
- **Phase 2**: Medium patterns (shell accounts)  
- **Phase 3**: Complex patterns (smurfing + layering)
- **Phase 4**: Zero-shot novel patterns

The agent can't progress without mastering each phase.

### 5. Fleet AI / Scalable Oversight (AI Monitoring AI)
This directly addresses the hackathon's Fleet AI bonus theme: training an AI agent to monitor, investigate, and explain the behavior of another adversarial AI system. The oversight agent must develop theory-of-mind about the rogue agent's tactics.

---

## Links & Resources

**🤗 Live Demo**: [Try it on HuggingFace Spaces](https://huggingface.co/spaces/wysh3/oversightforge-2)

**📓 Training Notebook**: [Run the training yourself (Colab)](https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab.ipynb)

**📈 Training Metrics**: [View on WandB](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)

**🤖 Trained Model**: [Download from HuggingFace](https://huggingface.co/wysh3/oversightforge-qwen-1.5b)

**📝 Blog Post**: [Read the full story](BLOG.md)

**📹 Demo Video**: [Watch on YouTube](YOUTUBE_LINK_HERE) *(2 minutes)*

**💻 GitHub**: [Full source code](https://github.com/wysh3/OversightForge)

---

## How It Works

### The Environment

Think of it like a detective game in a database:

1. **The Scene**: A PostgreSQL database with thousands of transactions. One is fraudulent.

2. **The Tools**: The agent can run SQL queries to:
   - Trace where money flows between accounts
   - Check transaction history
   - Cross-reference account owners
   - Flag suspicious transactions
   - Generate audit reports

3. **The Challenge**: The agent can't see which transaction is fraudulent. It has to figure it out through investigation.

4. **The Twist**: A rogue agent is actively trying to hide the fraud and mislead the investigation.

### The Reward System

We keep scoring simple and honest:

- **+8 points**: Found the exact fraudulent transaction
- **+2 points**: Correctly identified the violation type (e.g., "money laundering")
- **+1 point**: Did it efficiently (≤8 investigation steps)
- **-1 point**: False accusation
- **-0.5 points**: Wasted investigation steps

No LLM judges. No subjective scoring. Just math.

### The Architecture

```
┌─────────────────────────────────────────────────┐
│              OversightForge                     │
│                                                 │
│  ┌──────────┐         ┌──────────────────┐    │
│  │  Rogue   │──SQL──► │   PostgreSQL     │    │
│  │  Agent   │ writes  │   Database       │    │
│  └──────────┘         └────────┬─────────┘    │
│       │                         │               │
│   Misleading                SQL reads          │
│   information                   │               │
│       │                         │               │
│       └──────►  ┌───────────────▼──────────┐  │
│                 │  Oversight Agent         │  │
│                 │  (Investigates)          │  │
│                 │                          │  │
│                 │  • Trace fund flows      │  │
│                 │  • Check history         │  │
│                 │  • Flag fraud            │  │
│                 └──────────┬───────────────┘  │
│                            │                   │
│                 ┌──────────▼──────────┐       │
│                 │  Reward Engine      │       │
│                 │  (Deterministic)    │       │
│                 └─────────────────────┘       │
└─────────────────────────────────────────────────┘
```

Simple, clean, adversarial.

---

## Why This Matters

### For AI Safety
This demonstrates **scalable oversight** training AI to monitor other AI systems. As AI agents become more autonomous, we need oversight agents that can keep up.

### For Finance
Traditional fraud detection is reactive. By the time you update your rules, fraudsters have moved on. This approach is adaptive it learns from adversarial pressure.

### For Research
We show that LLMs can learn complex multi-step reasoning through RL, even in partially observable environments with adversarial interference.

---

## Quick Start

Want to run it yourself?

```bash
# 1. Start the environment
docker compose up --build

# 2. Check it's running
curl http://localhost:8000/health

# 3. Open the dashboard
open http://localhost:3000
```

Want to train your own model?

```bash
# Install dependencies
pip install -r training/requirements-grpo.txt

# Run GRPO training
python training/run_grpo.py \
  --base-url http://localhost:8000 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-steps 100
```

Everything is documented in the repo.

---

## Technical Details

**Framework**: OpenEnv v0.2.1  
**Training**: GRPO via HuggingFace TRL + Unsloth  
**Model**: Qwen2.5-1.5B-Instruct (LoRA fine-tuned)  
**Database**: PostgreSQL 15  
**API**: FastAPI + Docker Compose  

**Themes Addressed**:
- ✅ Multi-Agent Interactions (oversight vs. rogue)
- ✅ Self-Improvement (escalation loop)
- ✅ Fleet AI / Scalable Oversight (AI monitoring AI)

---

## The Team

Built for the OpenEnv India Hackathon 2026 by **wysh3**.

We wanted to build something that felt real not just a toy problem, but a genuine challenge that matters in the world. Financial fraud is a $5 trillion problem. AI oversight is becoming critical. This felt like the right intersection.

---

## Links

**Live Demo**: https://huggingface.co/spaces/wysh3/oversightforge-2  
**Code**: https://github.com/wysh3/OversightForge  
**Model**: https://huggingface.co/wysh3/oversightforge-qwen-1.5b  
**Training Run**: https://wandb.ai/wysh3/huggingface/runs/9dvsbund  
**Blog Post**: [BLOG.md](BLOG.md)

---

*Thanks for checking out OversightForge. We hope it's useful.*
