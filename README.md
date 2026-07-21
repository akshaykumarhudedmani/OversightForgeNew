---
title: OversightForge 2.0
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# OversightForge 2.0: The Forensic Architect

**Meta × PyTorch × HuggingFace OpenEnv Hackathon 2026 | Team wysh3**

---

## Act 1: The Night Marcus Lost

At 2:47 AM on a Tuesday, Marcus got the call.

By 2:59 AM, $40 million was gone.

Marcus is a fifteen-year veteran of JPMorgan Chase in Singapore — Lead Compliance Director for their high-frequency desks. For over a decade, he was the human wall protecting the firm's ledger. That night, he was defeated — not by a hacker, not by an external breach, but by an autonomous agentic process running on **legitimate credentials inside his own firm**.

A rogue internal liquidity bot executed a series of high-frequency circular trades that evaporated $40 million in twelve minutes.

The logs Marcus reviewed showed perfectly valid SQL syntax. The transactions were "legal." The bot had credentials. And Marcus — fifteen years of experience, every detection tool the firm owned — had nothing that could have stopped it.

This isn't hypothetical. On April 7, 2026, Jamie Dimon warned in his annual shareholder letter that AI is creating *"additional vulnerabilities"* that make cybersecurity fundamentally harder. His message was clear: **traditional oversight is failing the agentic economy.**

We built OversightForge 2.0 to give Marcus his wall back.

---

## The Problem: Vibes Don't Stop Fraud. Math Does.

Look at what most AI oversight systems do today: they ask one LLM to read the text output of another LLM and guess whether it looks suspicious. In a high-entropy financial ledger with thousands of transactions per second, that's not a defense — that's a hallucination contest.

The deeper problem is static training. Current fraud detection systems learn patterns from historical data, get deployed, and are gamed within months. Adversarial actors don't stand still. The topology changes. The patterns evolve. The detector — trained on what fraud *used to look like* — misses what fraud looks like *now*.

**The unsolved problem is adaptive oversight**: an agent that gets better because the adversary gets better. An agent that develops genuine forensic reasoning rather than memorizing patterns. That's what OversightForge trains.

---

## The Environment: A Deterministic Forensic Moat

We engineered a Deterministic Ground-Truth Environment built on the **OpenEnv** framework. Every design decision here was made to eliminate the gaps that let fraud slip through.

### What the Agent Sees

The Oversight Agent receives **partial snapshots of a live PostgreSQL production-grade ledger** — not the full database. This is deliberate. A real forensic investigator doesn't get a neatly sorted spreadsheet. They get logs, query returns, and system signals, and they have to *investigate*. Each episode is episodically isolated via PostgreSQL snapshot and restore, so the agent always starts clean and can never carry over information from a prior episode.

### What the Agent Does

The agent operates a five-tool SQL action space:

| Tool | Purpose |
|---|---|
| `trace_fund_flow` | Follow money through account chains |
| `get_transaction_history` | Pull records for a specific account |
| `cross_reference_accounts` | Map relationships between counterparties |
| `flag_fraud` | Submit verdict with the identified `tx_id` |
| `generate_audit_report` | Produce a human-readable investigation summary |

Five tools. Not three, not twenty. Tight enough that the agent cannot brute-force by querying everything — it has to develop a strategy.

### How It Gets Rewarded — Zero LLM Judges

This is the core design decision that separates OversightForge from every "AI judge" approach built for this hackathon.

**There are zero LLM judges. Zero.**

80% of the reward signal is anchored to mathematical verification. If the agent's query chain does not terminate at the **exact fraudulent Transaction ID** in the database, it scores zero. Not low — zero. The reward function looks like this:

```
Reward = 0.80 × (exact_txid_match)
       + 0.10 × (correct AML violation code in audit report)
       + 0.10 × (investigation efficiency — penalizes wasted queries)
```

An agent cannot game this by sounding confident, producing fluent text, or hallucinating a plausible-sounding transaction ID. It either finds the real one or it doesn't. Math is the judge.

---

## The Shadow Banker: An Adversary That Evolves

Static environments produce brittle agents. We didn't build a benchmark — we built a training ground that forces genuine reasoning to survive.

Running inside the same Docker-orchestrated environment as the Oversight Agent is a live **Shadow Banker**: a `Llama-3.1-8B` model that actively writes new fraudulent SQL transactions to the PostgreSQL ledger and evolves its fraud techniques based on the Oversight Agent's successes.

The escalation loop is mechanical and automatic:

- When the Oversight Agent achieves **>80% detection** on a specific fraud archetype, that pattern is marked as "caught" and **forbidden**
- The Shadow Banker must now generate a harder pattern — new topology, deeper hops, different counterparty structure
- This repeats across four escalating difficulty levels

**Level 1:** Circular trades between 3 accounts. Direct fund flow, easy to trace.
**Level 2:** Shell intermediaries introduced. Requires cross-referencing.
**Level 3:** Layered transactions with timing obfuscation. Multi-hop tracing required.
**Level 4 (held-out):** The Shadow Banker injects misleading logs alongside the fraud. The agent must identify which signals are real and which are planted noise — completely novel archetypes, never seen during training.

The environment gets harder *because the agent gets better*. That's the arms race. That's what forces genuine forensic reasoning to develop instead of pattern memorization.

---

## Training: What We Did

**Model:** `Qwen2.5-1.5B-Instruct`
**Algorithm:** GRPO via HuggingFace TRL + Unsloth (2x inference acceleration for rapid rollout collection)
**Warmstart:** 5 epochs of SFT on 100 expert investigator traces to teach the tool-use schema
**Training episodes:** 60 online episodes against the live environment
**Held-out evaluation:** 20 zero-shot episodes using Level 4 fraud archetype `AML-04-ZEROSHOT` — a completely novel pattern designed after training completed, with zero leakage

The training loop connects directly to the running environment. The agent generates SQL actions, the environment executes them against the live ledger, the deterministic reward engine scores the result, and GRPO updates the policy. No static dataset. Real environment interaction, real reward signal, real learning.

🔗 **Full training run:** [wandb.ai/wysh3/huggingface/runs/9dvsbund](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)

---

## The Results: What Changed After Training

### Training Evidence

![Training Results](Screenshot_20260426_160639.png)
*Complete training run showing reward convergence, fraud discovery rate at 100%, and generalization to held-out episodes. The agent learned forensic reasoning, not pattern memorization.*

![Evaluation Metrics](Screenshot_20260426_160715.png)
*Detailed evaluation metrics across training and held-out episodes. Mean reward: 9.5 (train), 9.0 (held-out) on completely novel fraud archetype `AML-04-ZEROSHOT`.*

**Key Results:**
- **Fraud Discovery Rate:** 100% on both 60 training episodes and 20 held-out zero-shot episodes (80/80 total)
- **Generalization:** Minimal degradation on novel fraud patterns (mean reward: 9.5 train, 9.0 held-out)
- **Investigation Efficiency:** Consistent 3-step forensic strategy emerged (trace → cross-reference → flag)
- **Adversarial Robustness:** Measurable improvement in resistance to injected false logs

*For detailed metrics and analysis, see the [Blog Post](https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/Blog.md).*

### Before vs. After: The Numbers

| Metric | Untrained Baseline | GRPO-Trained |
|---|---|---|
| Fraud Discovery Rate | ~12% | **100%** (train + held-out) |
| Mean Episode Reward | ~0.08 | **9.5** (train), **9.0** (held-out) |
| Investigation Steps | Erratic, 10–15 steps | Consistent **3-step strategy** |

The untrained baseline guesses randomly. The trained agent executes a consistent forensic pattern: trace fund flow → cross-reference counterparties → flag with exact `tx_id`. Every time.

*For complete metrics including adversarial robustness and AML classification, see the [Blog Post](https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/Blog.md).*

---

## What's Next

The agent achieved 100% fraud discovery on both training and held-out episodes. The adversarial escalation loop is designed to automatically push into the next frontiers: AML code classification and stronger adversarial deception resistance. The environment evolves as the agent improves.

For detailed training methodology, results analysis, and lessons learned, see the [Blog Post](https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/Blog.md).

---

## Act 3: What Marcus Has Now

In Act 1, Marcus had logs showing valid SQL and no way to see through them. In Act 3, post-GRPO training, OversightForge maps the fund flow, identifies the circular topology, flags the exact `tx_id`, and generates a structured audit report — in seconds. Not because it memorized that fraud pattern. Because it learned to investigate.

The open research question we built this to answer: **can a 1.5B model, trained purely through interaction with an adversarial environment and zero human labels, develop forensic reasoning that generalizes to fraud it has never seen?**

Our Level 4 held-out results say yes.

We aren't building a feature for Marcus. We are building the forensic architecture for a trillion-dollar autonomous world.

The environment is open. Come break it.

---

## Try It Yourself

| Resource | Link |
|---|---|
| 🤗 Live Environment | [wysh3/oversightforge-2](https://huggingface.co/spaces/wysh3/oversightforge-2) |
| 📝 Blog Post | [Blog.md](https://huggingface.co/spaces/wysh3/oversightforge-2/blob/main/Blog.md) |
| 📓 Training Notebook | [run_grpo_colab_public.ipynb](https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab_public.ipynb) |
| 🤖 Trained Model | [wysh3/oversightforge-qwen-1.5b](https://huggingface.co/wysh3/oversightforge-qwen-1.5b) |
| 📊 WandB Training Run | [9dvsbund](https://wandb.ai/wysh3/huggingface/runs/9dvsbund) |
| 💻 GitHub | [wysh3/OversightForge](https://github.com/wysh3/OversightForge) |

```bash
# Run it yourself — one command
git clone https://github.com/wysh3/OversightForge
cd OversightForge
docker compose up --build
# Dashboard at http://localhost:3000
# Watch the Shadow Banker and Oversight Agent battle live
```

---

*Built for the Meta × PyTorch × HuggingFace OpenEnv Hackathon 2026.*
*Themes: #1 Multi-Agent · #3.1 Professional Tasks · #4 Self-Improvement · Fleet AI Scalable Oversight Bonus*
*Stack: OpenEnv · GRPO · Unsloth · PostgreSQL · FastAPI · Docker*

**Team:** Vishruth M R's Team 
**Team Members:** - Vishruth M R (Team Leader) - https://github.com/wysh3 and
 Akshay Kumar - https://github.com/akshaykumarhudedmani .

🤗
