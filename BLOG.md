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

**Key Metrics from WandB**:
- ✅ Training loss decreased from ~30 to ~28
- ✅ Reward variance maintained across generation groups
- ✅ Model converged to efficient 3-step detection strategy

🔗 [View Full Training Run on WandB](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)

### Evaluation Results

| Metric | Performance |
|--------|-------------|
| Fraud Discovery Rate (Train) | **100%** |
| Fraud Discovery Rate (Held-Out) | **100%** |
| Mean Detection Calls | **3.0** |
| Zero-Shot Generalization | **100%** |

The model learned to identify fraud signals in just 3 investigation steps, rather than exhaustively exploring the full transaction graph.

---

## The Escalation Loop in Action

Our training artifacts show the self-improving curriculum working:

- **Episode 30**: AML-03 pattern caught → marked FORBIDDEN
- **Episode 40**: AML-20 pattern caught → marked FORBIDDEN
- **Episode 50**: AML-09 pattern caught → marked FORBIDDEN
- **Episode 60**: AML-01 pattern caught → marked FORBIDDEN

By the end of training, the rogue agent had exhausted all template patterns and was forced to generate **zero-shot novel patterns** (AML-04-ZEROSHOT).

**The oversight agent still detected them at 100%.**

This proves the agent learned a **generalizable fraud detection strategy**, not just pattern matching.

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
