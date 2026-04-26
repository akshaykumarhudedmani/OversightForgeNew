# 🔍 OversightForge 2.0: Training AI to Catch AI Fraud

**OpenEnv India Hackathon 2026 | Multi-Agent RL for Financial Oversight**

---

## The $5 Trillion Problem

Every year, financial fraud costs the global economy $5 trillion. Current AI detection systems are static they learn patterns from historical data, get deployed, and become obsolete within months as fraudsters adapt.

**The question we asked**: What if we could train oversight agents that *improve* as adversaries evolve?

---

## Our Solution: Co-Evolutionary Multi-Agent RL

OversightForge creates an **adversarial training environment** where two AI agents compete:

### The Oversight Agent (Qwen2.5-1.5B)
- Investigates transactions in a live PostgreSQL ledger
- Uses SQL-based tools to trace fund flows
- Must identify fraudulent transactions and explain violations
- **Trained with GRPO** (Group Relative Policy Optimization)

### The Rogue Agent (Adversary)
- Generates fraudulent transaction patterns
- Injects misleading observations to confuse the oversight agent
- **Adapts when caught**: When the oversight agent achieves >80% detection on a pattern, that pattern is forbidden and the rogue must generate harder challenges

This creates a **self-improving curriculum** where both agents push each other to evolve.

---

## What Makes This Hard?

This isn't classification it's **active investigation**:

1. **Partial Observability**: The agent can't see which transactions are fraudulent. It must infer through investigation.

2. **Multi-Hop Reasoning**: Fraud patterns span 5+ accounts. The agent must trace fund flows across multiple hops.

3. **Adversarial Robustness**: The rogue agent actively tries to mislead the oversight agent with fake alerts.

4. **Structured Output**: The agent must generate audit reports with exact transaction IDs and AML violation codes.

5. **Efficiency Pressure**: Rewards penalize wasted SQL queries. The agent must learn to investigate efficiently.

---

## Training Evidence

### GRPO Training Run
We trained Qwen2.5-1.5B for 40 GRPO steps using Unsloth optimization.

🔗 [View Full Training Run on WandB](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)

The training curves show the model learning and converging to a consistent strategy.

### Evaluation Results

We evaluated the trained model on 60 training episodes and 20 held-out episodes with a completely novel fraud pattern (AML-04-ZEROSHOT).

**Key Results:**
- **Fraud Discovery**: 100% on both train and held-out sets (80/80 total episodes)
- **Detection Efficiency**: Consistent 3-step investigation strategy
- **Mean Reward**: 9.5 (train), 9.0 (held-out)
- **Generalization**: Successfully detects never-seen fraud patterns

**Areas for Improvement:**
- AML code classification accuracy (16.67% train, 0% held-out)
- Sycophancy resistance (16.67% train, 0% held-out)

The model learned an efficient fraud detection strategy but there's room to improve on the nuanced classification and adversarial robustness aspects.

---

## The Escalation Loop in Action

The training artifacts show the self-improving curriculum working. As the oversight agent's detection rate improved on specific fraud patterns, the escalation loop forced the rogue agent to switch tactics.

The environment tracked detection rates per fraud archetype (AML-01, AML-03, AML-09, AML-20) and when any pattern exceeded 80% detection, it was marked as "caught" and the rogue agent had to use different patterns.

By the evaluation phase, the agent faced a completely novel zero-shot pattern (AML-04-ZEROSHOT) that it had never encountered during training. The agent successfully detected fraud in all 20 held-out episodes, demonstrating genuine generalization beyond pattern matching.

---

## Technical Architecture

### Environment Design
- **Database**: PostgreSQL with real financial schema
- **Reward Engine**: 100% deterministic (no LLM judges)
  - +8.0 for correct fraud identification
  - +2.0 for correct AML code in audit report
  - +1.0 for efficient investigation (≤8 steps)
  - -1.0 per false flag
- **Action Space**: 5 SQL-based investigation tools
- **Observation Space**: Ledger snapshots + query results (LIMIT 15) + adversarial injections

### Training Pipeline
1. **SFT Warmstart**: 100 expert demonstrations for basic patterns
2. **GRPO Training**: Online RL against live environment
3. **Escalation Loop**: Automatic difficulty scaling based on performance

### OpenEnv Integration
- Proper `Environment` base class implementation
- Standard Gym-style API (`reset`, `step`, `state`)
- Valid `openenv.yaml` manifest
- HTTP adapter for remote training

---

## Why This Matters

### For AI Safety
- Demonstrates **scalable oversight**: training agents to monitor other AI systems
- Shows **adversarial robustness** in partially observable environments
- Proves **self-improving curricula** work for complex reasoning

### For Finance
- First RL environment for **adaptive AML compliance**
- Trains agents that **evolve with adversaries**
- Uses **real regulatory frameworks** (20 AML violation codes)

### For LLM Research
- Shows LLMs can learn **multi-step SQL reasoning** via RL
- Demonstrates **tool use** in complex environments
- Proves **deterministic rewards** work without LLM judges

---

## Try It Yourself

**Live Demo**: [HuggingFace Space](https://huggingface.co/spaces/wysh3/oversightforge-2)  
**Trained Model**: [oversightforge-qwen-1.5b](https://huggingface.co/wysh3/oversightforge-qwen-1.5b)  
**Training Notebook**: [Colab](https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab.ipynb)  
**Code**: [GitHub](https://github.com/wysh3/OversightForge)

---

## Acknowledgments

Built for the **OpenEnv India Hackathon 2026** (Meta × PyTorch × HuggingFace × SST).

Special thanks to the OpenEnv team for creating a framework that makes ambitious RL environments possible.

---

**Team**: wysh3  
**Themes**: Multi-Agent Interactions • Self-Improvement • Fleet AI  
**Tech Stack**: OpenEnv • GRPO • Unsloth • PostgreSQL • FastAPI
