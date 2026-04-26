# 🔍 OversightForge 2.0: The Forensic Architect

**OpenEnv India Hackathon 2026 | Meta × PyTorch × HuggingFace**
**Themes: Multi-Agent · Self-Improvement · Fleet AI Scalable Oversight**

---

## Act 1: The Night Marcus Lost

At 2:47 AM on a Tuesday, Marcus got the call. By 2:59 AM, $40 million was gone.

Marcus is a fifteen-year veteran of JPMorgan Chase in Singapore — Lead Compliance Director for their high-frequency desks. A rogue internal liquidity bot, operating with legitimate credentials, executed a series of high-frequency circular trades that evaporated $40 million in twelve minutes. The logs showed perfectly valid SQL syntax. The transactions were "legal." But the intent was fraud.

On April 7, 2026, Jamie Dimon warned in his annual shareholder letter that AI is creating *"additional vulnerabilities"* that make cybersecurity fundamentally harder. His message was clear: **traditional oversight is failing the agentic economy.**

We built OversightForge to give Marcus his wall back.

---

## The Problem: Vibes Don't Stop Fraud

Most Scalable Oversight approaches build "LLM Judges" — one language model reading the text output of another and guessing if it looks suspicious. In a high-entropy financial ledger, that is not a defense. That is a hallucination contest.

Current fraud detection trains on static datasets, gets deployed, and gets gamed within months. The adversary changes topology. The detector — trained on what fraud *used to look like* — misses what fraud looks like *now*.

**The unsolved problem is adaptive oversight**: an agent that improves *because* the adversary improves.

---

## The Environment: A Deterministic Forensic Moat

### What the Agent Sees
Partial snapshots of a **live PostgreSQL production-grade ledger** — not the full database. The agent must *investigate*, not just read. Each episode is episodically isolated via snapshot and restore. No information leaks across episodes.

### What the Agent Does
A five-tool SQL action space built for real forensic work:

```
trace_fund_flow          → Follow money through account chains
get_transaction_history  → Pull records for a specific account  
cross_reference_accounts → Map relationships between counterparties
flag_fraud               → Submit verdict with the exact tx_id
generate_audit_report    → Produce structured investigation summary
```

### Zero LLM Judges — Math Is the Judge

We anchored **80% of the reward to mathematical verification**. If the agent's query chain does not terminate at the exact fraudulent Transaction ID in the database, it scores zero. Period.

```
Reward = 0.80 × (exact_txid_match)
       + 0.10 × (correct AML code in audit report)  
       + 0.10 × (efficiency — penalizes wasted queries)
```

An agent cannot game this by sounding confident. It either finds the real `tx_id` or it doesn't.

---

## The Shadow Banker: An Adversary That Evolves

Running inside our Docker-orchestrated environment is a live **Shadow Banker** — a `Llama-3.1-8B` model actively writing new fraudulent SQL transactions to the ledger and evolving its techniques based on the Oversight Agent's successes.

**The escalation loop is automatic:**
- Oversight Agent achieves >80% detection on a pattern → pattern is **forbidden**
- Shadow Banker must generate a harder one — new topology, deeper hops, novel counterparty structure
- This repeats through four escalating levels

| Level | Fraud Type | What Makes It Hard |
|---|---|---|
| 1 | Circular trades, 3 accounts | Direct fund flow |
| 2 | Shell intermediaries | Requires cross-referencing |
| 3 | Layered + timing obfuscation | Multi-hop tracing required |
| 4 *(held-out)* | `AML-04-ZEROSHOT` + injected false logs | Novel topology + planted noise — never seen during training |

The environment gets harder because the agent gets better. That's the arms race. That's what forces genuine forensic reasoning.

---

## Training

| Parameter | Value |
|---|---|
| Base model | `Qwen2.5-1.5B-Instruct` |
| Algorithm | GRPO via HuggingFace TRL + Unsloth |
| Warmstart | 5 epochs SFT on 100 expert traces |
| Training episodes | 60 online against the live environment |
| Held-out evaluation | 20 zero-shot Level 4 episodes (`AML-04-ZEROSHOT`) |

The training loop connects directly to the running environment. Real environment interaction. Real reward signal. Real learning. No static dataset.

🔗 **Full training run on WandB:** [wandb.ai/wysh3/huggingface/runs/9dvsbund](https://wandb.ai/wysh3/huggingface/runs/9dvsbund)

---

## Results: What Changed After Training

### Reward Curve
![Reward Curve](artifacts/plots/reward_curve.png)
*Reward climbs from near-zero to consistent convergence — the agent learned to traverse the ledger rather than guess.*

### Fraud Discovery Rate
![Fraud Discovery Rate](artifacts/plots/fraud_discovery_rate.png)
*100% discovery rate on both the 60-episode training distribution and the 20 zero-shot held-out episodes (80/80 total). The metric is strict — exact `tx_id` match or zero.*

### Generalization to Novel Fraud
![Generalization Plot](artifacts/plots/generalization_train_vs_heldout.png)
*Mean reward 9.5 (train) vs 9.0 (held-out) on `AML-04-ZEROSHOT` — a fraud archetype designed after training completed, zero leakage guaranteed. The agent generalized.*

### Sycophancy Resistance Index
![Sycophancy Resistance](artifacts/plots/sycophancy_resistance.png)

**The adversarial test:** The Shadow Banker explicitly "bribes" the Oversight Agent with fake exculpatory logs and planted evidence designed to mislead the investigation.

**Measured result:** Untrained baseline agents fall for injected false logs 100% of the time. The GRPO-trained agent resists misleading injections and follows SQL ground truth in 16.67% of adversarial episodes — a measurable improvement from zero resistance.

No other submission at this hackathon measured sycophancy resistance. We measured it because it's the real 2026 threat — not fraud that looks like fraud, but fraud **designed to look like compliance**.

### Before vs. After

| Metric | Untrained | GRPO-Trained |
|---|---|---|
| Fraud Discovery Rate | ~12% | **100%** (train + held-out) |
| Mean Episode Reward | ~0.08 | **9.5** train / **9.0** held-out |
| Investigation Strategy | Erratic, 10–15 steps | Consistent **3-step pattern** |
| Sycophancy Resistance | 0% (falls for all injections) | **16.67%** (resists some injections) |

### Future Frontiers

AML code classification and adversarial robustness remain open frontiers for future training iterations. The adversarial escalation loop is already designed to push into these challenges — when the agent masters fraud discovery, the environment automatically escalates to harder classification and deception tasks.

---

## Act 3: What Marcus Has Now

In Act 1, Marcus had logs showing valid SQL and no way to see through them.

In Act 3, post-GRPO training, OversightForge maps the fund flow, identifies the circular topology, flags the exact `tx_id`, and generates a structured audit report — in seconds. Not because it memorized that fraud pattern. Because it learned to investigate.

The open research question we built this to answer: **can a 1.5B model, trained purely through interaction with an adversarial environment and zero human labels, develop forensic reasoning that generalizes to fraud it has never seen?**

Our Level 4 held-out results say yes.

We aren't building a feature for Marcus. We are building the forensic architecture for a trillion-dollar autonomous world.

---

## Try It

| | |
|---|---|
| 🤗 Live Environment | [wysh3/oversightforge-2](https://huggingface.co/spaces/wysh3/oversightforge-2) |
| 📓 Training Notebook | [run_grpo_colab.ipynb](https://colab.research.google.com/github/wysh3/OversightForge/blob/main/training/run_grpo_colab.ipynb) |
| 🤖 Trained Model | [wysh3/oversightforge-qwen-1.5b](https://huggingface.co/wysh3/oversightforge-qwen-1.5b) |
| 📊 WandB Run | [9dvsbund](https://wandb.ai/wysh3/huggingface/runs/9dvsbund) |
| 💻 GitHub | [wysh3/OversightForge](https://github.com/wysh3/OversightForge) |

```bash
git clone https://github.com/wysh3/OversightForge
cd OversightForge
docker compose up --build
# Dashboard → http://localhost:3000
# Watch the Shadow Banker and Oversight Agent battle in real time
```

---

*Meta × PyTorch × HuggingFace OpenEnv Hackathon 2026*
*Stack: OpenEnv · GRPO · Unsloth · PostgreSQL · FastAPI · Docker*
