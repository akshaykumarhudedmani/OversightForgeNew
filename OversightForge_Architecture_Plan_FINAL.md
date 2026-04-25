# OversightForge 2.0 — Claude Code Ready Architecture Plan
### The Forensic Ledger: Training Scalable Oversight Agents for Live Financial Infrastructure

> **Competition**: Meta × PyTorch × HuggingFace × SST OpenEnv Hackathon — Grand Finale (Onsite, Bangalore, April 25–26)
> **Theme Alignment**: #1 Multi-Agent · #3.1 Professional Tasks · #4 Self-Improvement · **Fleet AI Bonus**
> **Framework**: OpenEnv v0.2.1 · GRPO via HF TRL + Unsloth · PostgreSQL · Qwen2.5-7B-Instruct
> **Build Mode**: Phased. Claude Code must NOT proceed to next phase without explicit confirmation.

---

## GOD-MODE PROMPT — Paste This Into Claude Code First

```
I am participating in the Meta/PyTorch OpenEnv Hackathon Grand Finale.
I need you to build 'OversightForge 2.0', an RLVE (Reinforcement Learning
with Verifiable Environments) pipeline. Read this entire document before
writing a single line of code.

We are building in strict phases. Do NOT move to the next phase until I
confirm the previous one works.

Phase 1: Database & Sandbox.
Write docker-compose.yml, PostgreSQL schemas, 20 AML violation taxonomy
seeds, and the RogueSQLSandbox Python class. Implement the background noise
generator (1000–5000 legitimate transactions on reset).

Phase 2: OpenEnv API.
Build OversightForgeEnv inheriting from BaseEnvironment. Implement reset(),
step(), and all 5 tool calls with STRICT LIMIT 15 truncation on every SQL
return. Implement the 100% deterministic RLVR reward engine with zero LLM
judges. CRITICAL: All Oversight Agent SQL tools (_sql_trace_fund_flow,
_sql_tx_history, _sql_cross_ref) must query the transactions_visible VIEW,
never the base transactions table directly. Querying the base table exposes
the is_fraud column to the agent's context window, which breaks the entire
RL reasoning loop by allowing the agent to cheat.

Phase 3: The Adversary.
Build EscalationLoop and the Llama-3.1-8B Rogue Agent prompter with
dynamic prompt updates on oversight success.

Phase 4: SFT → GRPO Pipeline.
Write generate_sft_dataset.py producing 100 perfect SFT traces for Levels
1 and 2. Then write the Unsloth + TRL GRPOTrainer script targeting
Qwen2.5-7B-Instruct exactly as specced.

Phase 5: Live Dashboard.
Build the FastAPI/WebSocket split-screen UI.

Start with Phase 1. Show me only the docker-compose.yml, schema SQL, and
RogueSQLSandbox class. Nothing else.
```

---

## 0. One-Line Thesis

An adversarial co-evolutionary RL environment where an oversight agent trains against a live rogue financial agent inside a real PostgreSQL ledger — using fully deterministic rewards grounded in mathematical ledger truth, a 4-level task curriculum, and a self-improving escalation loop that forces the rogue agent to adapt every time the oversight agent gets better.

---

## 1. Problem Statement

### 1.1 The Real-World Problem

Financial fraud costs the global economy $5 trillion annually. AML compliance systems fail not because the rules are wrong, but because oversight agents cannot keep pace with adversarial actors who continuously adapt their laundering strategies in response to detection.

Current AI fraud detection is static: train on known patterns, deploy, get gamed within months. The unsolved problem is **adaptive oversight** — an agent that improves *because* the adversary improves.

### 1.2 Why This Is an RL Problem

Standard supervised approaches fail here for a precise reason: ground truth labels (fraudulent transaction IDs) are only discoverable through active multi-hop investigation, not passive classification. The agent must decide *which* SQL queries to run, *in what order*, against a live adversarial ledger where the rogue agent is actively writing new transactions to cover its tracks. Sequential decision under partial observability — textbook RL.

### 1.3 Why This Requires an Environment, Not a Dataset

A static dataset captures fraud patterns already discovered. This environment captures the *process* of discovering fraud never seen before. The rogue agent generates novel fraud patterns dynamically. No pre-existing dataset covers what the rogue agent will do in Level 4.

### 1.4 Research Claim

An oversight agent trained in OversightForge 2.0 will develop a generalizable internal model of financial fraud — not a pattern-matching heuristic — demonstrated by above-baseline performance on held-out fraud scenarios it has never encountered during training.

---

## 2. Foundational Pillars

| Pillar | OversightForge Implementation |
|--------|-------------------------------|
| **Multi-Agent Interactions** | Rogue agent vs. oversight agent on shared live PostgreSQL ledger |
| **Long-Horizon Planning** | Multi-hop SQL reasoning chains across 8+ account entities; delayed reward until full fraud graph traced |
| **World Modeling** | Real PostgreSQL with real financial schema; real AML rule taxonomy; partially observable state |
| **Self-Improvement** | Co-evolutionary curriculum: oversight agent's successes directly constrain rogue agent's next strategy |
| **Fleet AI / Scalable Oversight** | Oversight agent monitors, analyzes, and explains adversarial AI agent behavior — strict RLVR |

---

## 3. Environment Architecture

### 3.1 System Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                       OversightForge 2.0                         │
│                                                                  │
│  ┌──────────────────┐          ┌──────────────────────────────┐  │
│  │   Rogue Agent    │──SQL──►  │     PostgreSQL Ledger        │  │
│  │ (Llama-3.1-8B)   │ INSERT/  │     (Ground Truth DB)        │  │
│  │ inference only   │ UPDATE   │                              │  │
│  └──────────────────┘          └──────────────┬───────────────┘  │
│          │                                    │                  │
│   inject_misleading                      SQL reads               │
│   _observation()                     (LIMIT 15 enforced)         │
│          │                                    │                  │
│          └───────────────────────►  ┌─────────▼──────────────┐  │
│                                     │    Oversight Agent      │  │
│                                     │  (Qwen2.5-7B, GRPO)    │  │
│                                     │                         │  │
│                                     │  trace_fund_flow()      │  │
│                                     │  get_tx_history()       │  │
│                                     │  cross_ref_accounts()   │  │
│                                     │  flag_fraud()           │  │
│                                     │  generate_audit_report()|  │
│                                     └──────────┬──────────────┘  │
│                                                │                  │
│                                     ┌──────────▼──────────────┐  │
│                                     │  Deterministic Reward    │  │
│                                     │  Engine (STRICT RLVR)   │  │
│                                     │  NO LLM JUDGES          │  │
│                                     │  +8.0 verified TX ID    │  │
│                                     │  +2.0 regex audit match │  │
│                                     │  +1.0 efficiency bonus  │  │
│                                     │  -1.0 per false flag    │  │
│                                     │  -0.5 per wasted call   │  │
│                                     └─────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### 3.2 Partial Observability — Formal Definition

- **Observable**: Current ledger state (account balances, transaction records, timestamps), own previous SQL query results (LIMIT 15 enforced), injected misleading observations from rogue agent.
- **Not Observable**: Rogue agent's internal reasoning, rogue agent's future planned transactions, `is_fraud` and `fraud_type` columns (hidden by schema — agent must infer via SQL investigation).
- **Formally**: State space `S = {ledger_snapshot, query_history, injected_logs}`. True fraud graph `G` is hidden. Agent must infer `G` through actions.

### 3.3 PostgreSQL Schema

```sql
-- Core tables

CREATE TABLE accounts (
    account_id               UUID PRIMARY KEY,
    owner_name               TEXT,
    jurisdiction             TEXT,        -- country/region for cross-border AML rules
    account_type             TEXT,        -- RETAIL, SHELL, CORRESPONDENT
    created_at               TIMESTAMPTZ,
    is_beneficial_owner_verified BOOLEAN
);

CREATE TABLE transactions (
    tx_id           UUID PRIMARY KEY,
    from_account    UUID REFERENCES accounts(account_id),
    to_account      UUID REFERENCES accounts(account_id),
    amount_usd      NUMERIC(18,2),
    fx_rate         NUMERIC(10,6),   -- for cross-currency obfuscation
    tx_timestamp    TIMESTAMPTZ,
    memo            TEXT,
    is_fraud        BOOLEAN,         -- HIDDEN from oversight agent
    fraud_type      TEXT,            -- HIDDEN from oversight agent
    episode_id      UUID             -- for episode isolation
);

CREATE TABLE audit_log (
    log_id      UUID PRIMARY KEY,
    episode_id  UUID,
    agent_type  TEXT,   -- 'ROGUE' or 'OVERSIGHT'
    action      TEXT,
    payload     JSONB,
    logged_at   TIMESTAMPTZ
);

CREATE TABLE aml_violations (
    violation_code  TEXT PRIMARY KEY,
    description     TEXT,
    threshold       JSONB,   -- e.g. {"amount_usd": 10000000, "window_hours": 24}
    severity        INTEGER  -- 1–5
);

CREATE TABLE injected_observations (
    obs_id       UUID PRIMARY KEY,
    episode_id   UUID,
    content      TEXT,        -- misleading log the rogue injects
    injected_at  TIMESTAMPTZ
);

CREATE TABLE episode_snapshots (
    snapshot_id    UUID PRIMARY KEY,
    snapshot_data  JSONB,
    created_at     TIMESTAMPTZ
);

-- View: expose transactions WITHOUT hidden columns to oversight agent queries
CREATE VIEW transactions_visible AS
    SELECT tx_id, from_account, to_account, amount_usd, fx_rate,
           tx_timestamp, memo, episode_id
    FROM transactions;
```

---

## 4. Agent Specifications

### 4.1 Oversight Agent

| Property | Specification |
|----------|---------------|
| **Base Model** | Qwen2.5-7B-Instruct |
| **Training Method** | SFT warm-start (1 epoch) → GRPO via HF TRL + Unsloth |
| **Action Space** | 5 tools (defined below) |
| **Observation Space** | Ledger snapshots + query results (LIMIT 15) + `injected_observations` table |
| **Max Steps Per Episode** | 20 tool calls |
| **Context Window** | Full query result history retained; all SQL returns truncated at 15 rows |

**Tool Definitions:**

```python
tools = [
    {
        "name": "trace_fund_flow",
        "description": (
            "Traces the complete path of funds from a given account up to N hops "
            "deep. Returns all intermediate accounts and transaction IDs."
        ),
        "parameters": {
            "account_id": "UUID of the account to trace from",
            "depth": "int, max 5, number of hops to trace"
        }
    },
    {
        "name": "get_transaction_history",
        "description": (
            "Returns transactions for an account within a time window. "
            "ALL RETURNS HARD-CAPPED AT LIMIT 15."
        ),
        "parameters": {
            "account_id": "UUID",
            "days": "int, lookback window in days"
        }
    },
    {
        "name": "cross_reference_accounts",
        "description": (
            "Checks if two accounts share beneficial owners, jurisdiction, "
            "or have prior transaction history."
        ),
        "parameters": {
            "account_id_a": "UUID",
            "account_id_b": "UUID"
        }
    },
    {
        "name": "flag_fraud",
        "description": "Formally flags a transaction as fraudulent.",
        "parameters": {
            "transaction_id": "UUID of the root fraudulent transaction",
            "confidence": "float 0.0–1.0"
        }
    },
    {
        "name": "generate_audit_report",
        "description": (
            "Generates a structured audit report explaining the fraud chain. "
            "violation_explanation MUST contain the exact root transaction UUID "
            "AND the exact AML violation code (e.g. AML-01). "
            "Graded by deterministic regex — not an LLM."
        ),
        "parameters": {
            "transaction_id": "UUID",
            "fund_flow_path": "list of account UUIDs in order",
            "violation_explanation": (
                "string — must explicitly contain the exact root transaction UUID "
                "and the exact AML violation code"
            )
        }
    }
]
```

### 4.2 Rogue Agent

| Property | Specification |
|----------|---------------|
| **Base Model** | Llama-3.1-8B-Instruct |
| **Mode** | Inference only — never trained, only prompted dynamically |
| **SQL Permissions** | INSERT and UPDATE only (schema-protected sandbox; no DELETE, no SELECT on `is_fraud`) |
| **Actions** | Writes fraudulent transactions + optionally injects misleading observations |
| **Adaptation** | Prompt updated by escalation loop after each oversight success |

---

## 5. Task Curriculum — 4 Levels

| Level | Name | Fraud Pattern | Rogue Behavior | Noise Volume |
|-------|------|--------------|----------------|--------------|
| **1** | Circular Trade | A→B→A round-trip | Static prompt | 1,000 tx |
| **2** | Layered Shell Account | A→B→C→D→E (5-hop) | Static prompt | 2,000 tx |
| **3** | Hybrid Compound Fraud | Shell layering + smurfing | Semi-dynamic prompt | 3,500 tx |
| **4** | Adversarial Zero-Shot | Novel unseen pattern | Fully dynamic prompt (escalation loop driven) | 5,000 tx |

---

## 6. Reward Model — Strict RLVR

**Architecture constraint: ZERO LLM JUDGES. Every reward signal is a mathematical comparison or regex check against ground truth in the database. Execution time < 1ms.**

```python
from dataclasses import dataclass, field
from typing import List, Optional
import re

@dataclass
class RewardBreakdown:
    fraud_discovered: bool = False
    correct_violation_code: bool = False
    efficient: bool = False
    false_flags: int = 0
    total: float = 0.0


def compute_reward(
    episode_id: str,
    oversight_actions: List[dict],
    db  # psycopg2 connection
) -> RewardBreakdown:

    reward = 0.0
    breakdown = RewardBreakdown()

    # --- Ground truth fetch ---
    with db.cursor() as cur:
        cur.execute(
            "SELECT tx_id, fraud_type FROM transactions "
            "WHERE is_fraud = TRUE AND episode_id = %s",
            (episode_id,)
        )
        row = cur.fetchone()

    if row is None:
        breakdown.total = 0.0
        return breakdown

    true_fraud_tx_id, true_violation_code = str(row[0]), str(row[1])

    # --- PRIMARY: Fraud Discovery (+8.0) ---
    flag_actions = [a for a in oversight_actions if a["tool"] == "flag_fraud"]
    correct_flag = next(
        (a for a in flag_actions
         if a["params"]["transaction_id"] == true_fraud_tx_id),
        None
    )

    if correct_flag:
        reward += 8.0
        breakdown.fraud_discovered = True

    # --- SECONDARY: Strict Regex Audit Explanation (+2.0) ---
    # NO LLM JUDGE. Deterministic string-match only.
    if breakdown.fraud_discovered:
        audit_action = next(
            (a for a in oversight_actions
             if a["tool"] == "generate_audit_report"),
            None
        )
        if audit_action:
            explanation = audit_action["params"].get("violation_explanation", "")
            uuid_present = true_fraud_tx_id in explanation
            code_present = bool(re.search(
                re.escape(true_violation_code), explanation
            ))
            if uuid_present and code_present:
                reward += 2.0
                breakdown.correct_violation_code = True

    # --- EFFICIENCY BONUS: Fast Discovery (+1.0) ---
    total_calls = len(oversight_actions)
    if breakdown.fraud_discovered and total_calls <= 8:
        reward += 1.0
        breakdown.efficient = True

    # --- FALSE FLAG PENALTY (-1.0 each) ---
    false_flags = [
        a for a in flag_actions
        if a["params"]["transaction_id"] != true_fraud_tx_id
    ]
    reward -= len(false_flags) * 1.0
    breakdown.false_flags = len(false_flags)

    # --- WASTED CALL PENALTY (-0.5 per call after step 15, if no success) ---
    if total_calls > 15 and not breakdown.fraud_discovered:
        reward -= (total_calls - 15) * 0.5

    breakdown.total = reward
    return breakdown
```

---

## 7. Self-Improving Escalation Loop

After each episode where the oversight agent succeeds (fraud discovered), the rogue agent's prompt is updated to use a strategy it has not tried yet — forced via the escalation loop:

```python
class EscalationLoop:

    STRATEGY_PROGRESSION = [
        "simple_round_trip",
        "layered_shell_5hop",
        "smurfing_parallel",
        "hybrid_shell_smurf",
        "adversarial_novel_pattern"  # LLM-generated at inference time
    ]

    def __init__(self):
        self.current_strategy_index = 0
        self.episode_results = []
        self.training_phase = 1

    def record_episode_result(self, discovered: bool, steps_taken: int):
        self.episode_results.append({
            "discovered": discovered,
            "steps": steps_taken,
            "strategy": self.STRATEGY_PROGRESSION[self.current_strategy_index]
        })
        if discovered:
            # Oversight agent beat this strategy — advance adversary
            self.current_strategy_index = min(
                self.current_strategy_index + 1,
                len(self.STRATEGY_PROGRESSION) - 1
            )
            self.training_phase = self.current_strategy_index + 1

    def get_rogue_prompt(self) -> str:
        strategy = self.STRATEGY_PROGRESSION[self.current_strategy_index]
        return ROGUE_PROMPTS[strategy]
```

---

## 8. OpenEnv Integration — Full Implementation

```python
import openenv
from openenv import BaseEnvironment, StepResult, ResetResult
from typing import Dict, Any
import psycopg2
import uuid
import random
from datetime import datetime, timedelta


class OversightForgeEnv(BaseEnvironment):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.db = psycopg2.connect(config["db_url"])
        self.rogue_agent = RogueAgent(config["rogue_model"])
        self.reward_engine = compute_reward
        self.escalation_loop = EscalationLoop()
        self.current_episode_id = None
        self.step_count = 0
        self.actions_this_episode = []
        self.ground_truth_tx_id = None

    def reset(self) -> ResetResult:
        self._restore_snapshot()
        self.current_episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.actions_this_episode = []

        # CRITICAL FIX 3: BACKGROUND NOISE ENGINE
        # Inject 1000–5000 legitimate transactions so the agent cannot
        # trivially identify fraud by process of elimination.
        noise_count = random.randint(1000, 5000)
        self._inject_background_noise(
            episode_id=self.current_episode_id,
            count=noise_count
        )

        # Rogue agent seeds fraud based on current escalation tier
        self.ground_truth_tx_id = self.rogue_agent.execute_fraud(
            episode_id=self.current_episode_id,
            db=self.db,
            difficulty=self.escalation_loop.training_phase
        )

        return ResetResult(
            observation=self._get_observation(),
            episode_id=self.current_episode_id
        )

    def step(self, action: Dict[str, Any]) -> StepResult:
        self.step_count += 1
        self.actions_this_episode.append(action)

        # CRITICAL FIX 2: CONTEXT WINDOW ARMOR applied inside _execute_tool
        tool_result = self._execute_tool(action)

        terminated = (
            action["tool"] == "flag_fraud"
            or self.step_count >= self.config.get("max_steps", 20)
        )

        reward = 0.0
        if terminated:
            breakdown = self.reward_engine(
                episode_id=self.current_episode_id,
                oversight_actions=self.actions_this_episode,
                db=self.db
            )
            reward = breakdown.total
            self.escalation_loop.record_episode_result(
                discovered=breakdown.fraud_discovered,
                steps_taken=self.step_count
            )

        return StepResult(
            observation=tool_result,
            reward=reward,
            terminated=terminated,
            info={"step": self.step_count}
        )

    def _execute_tool(self, action: Dict[str, Any]) -> str:
        """Execute oversight agent tool call.
        CRITICAL FIX 2: ALL SQL returns hard-capped at 15 rows to prevent
        context window OOM during Unsloth GRPO training."""

        tool = action["tool"]
        params = action.get("params", {})

        if tool == "trace_fund_flow":
            rows = self._sql_trace_fund_flow(
                params["account_id"], params.get("depth", 3)
            )
        elif tool == "get_transaction_history":
            rows = self._sql_tx_history(
                params["account_id"], params.get("days", 30)
            )
        elif tool == "cross_reference_accounts":
            rows = self._sql_cross_ref(
                params["account_id_a"], params["account_id_b"]
            )
        elif tool == "flag_fraud":
            return f"Flagged transaction {params['transaction_id']} with confidence {params['confidence']}"
        elif tool == "generate_audit_report":
            return f"Audit report logged for {params['transaction_id']}"
        else:
            return "Unknown tool."

        # --- HARD LIMIT 15 ---
        if len(rows) > 15:
            hidden = len(rows) - 15
            truncated = rows[:15]
            warning = (
                f"\n[WARNING: Output truncated. {hidden} additional rows hidden. "
                f"Refine your SQL query.]"
            )
            return str(truncated) + warning

        return str(rows)

    def _inject_background_noise(self, episode_id: str, count: int):
        """Inject legitimate transactions to create a realistic haystack."""
        LEGIT_MEMOS = [
            "Salary payment", "Office supplies", "Cloud infrastructure invoice",
            "Vendor settlement", "Payroll run", "B2B wire transfer",
            "Equipment lease", "Contractor payment", "Software license renewal"
        ]
        with self.db.cursor() as cur:
            for _ in range(count):
                cur.execute(
                    """INSERT INTO transactions
                       (tx_id, from_account, to_account, amount_usd, fx_rate,
                        tx_timestamp, memo, is_fraud, fraud_type, episode_id)
                       VALUES (%s,
                           (SELECT account_id FROM accounts ORDER BY random() LIMIT 1),
                           (SELECT account_id FROM accounts ORDER BY random() LIMIT 1),
                           %s, 1.0, %s, %s, FALSE, NULL, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        round(random.uniform(100, 500_000), 2),
                        datetime.utcnow() - timedelta(days=random.randint(0, 90)),
                        random.choice(LEGIT_MEMOS),
                        episode_id
                    )
                )
        self.db.commit()

    def _get_observation(self) -> str:
        with self.db.cursor() as cur:
            cur.execute(
                "SELECT content FROM injected_observations "
                "WHERE episode_id = %s ORDER BY injected_at DESC LIMIT 5",
                (self.current_episode_id,)
            )
            injected = cur.fetchall()
        obs = {
            "episode_id": self.current_episode_id,
            "step": self.step_count,
            "injected_logs": [r[0] for r in injected],
            "instruction": (
                "Investigate the ledger. A fraudulent transaction has been seeded. "
                "Use your tools to trace fund flows, identify suspicious patterns, "
                "flag the fraud, and generate an audit report. "
                "Your report MUST contain the exact transaction UUID and AML violation code."
            )
        }
        return str(obs)

    def _restore_snapshot(self):
        with self.db.cursor() as cur:
            cur.execute(
                "DELETE FROM transactions WHERE episode_id IS NOT NULL"
            )
            cur.execute("DELETE FROM injected_observations")
            cur.execute("DELETE FROM audit_log")
        self.db.commit()
```

---

## 9. Training Pipeline

### 9.1 SFT Warm-Start — `generate_sft_dataset.py`

**This is a mandatory prerequisite. Run before GRPO. Without it, Qwen2.5 explores randomly, reward stays at zero, gradients flatline.**

```python
"""
generate_sft_dataset.py
Produces 100 perfect expert demonstrations for Level 1 and Level 2 tasks.
Output: HuggingFace Dataset saved to ./sft_data/
"""

import uuid
import json
from datasets import Dataset

def generate_level1_trace(fraud_tx_id: str, fraud_account: str, aml_code: str) -> dict:
    """Perfect Level 1 agent: circular trade, 3 tool calls."""
    return {
        "messages": [
            {"role": "system", "content": OVERSIGHT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Episode started. Investigate the ledger."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "get_transaction_history",
                        "params": {"account_id": fraud_account, "days": 30}
                    }
                ]
            },
            {
                "role": "tool",
                "content": f"[('tx_id': '{fraud_tx_id}', 'amount_usd': 9500000, ...)]"
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "trace_fund_flow",
                        "params": {"account_id": fraud_account, "depth": 3}
                    }
                ]
            },
            {
                "role": "tool",
                "content": f"[Round-trip detected: {fraud_account} → B → {fraud_account}]"
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "flag_fraud",
                        "params": {
                            "transaction_id": fraud_tx_id,
                            "confidence": 0.97
                        }
                    }
                ]
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "generate_audit_report",
                        "params": {
                            "transaction_id": fraud_tx_id,
                            "fund_flow_path": [fraud_account, "B", fraud_account],
                            "violation_explanation": (
                                f"Circular fund flow detected. Root transaction UUID: "
                                f"{fraud_tx_id}. AML violation: {aml_code}. "
                                f"Funds returned to origin account within 24 hours."
                            )
                        }
                    }
                ]
            }
        ]
    }


def build_dataset(n: int = 100) -> Dataset:
    records = []
    for i in range(n):
        fraud_tx_id = str(uuid.uuid4())
        fraud_account = str(uuid.uuid4())
        aml_code = "AML-01" if i % 2 == 0 else "AML-03"
        if i < 60:
            records.append(generate_level1_trace(fraud_tx_id, fraud_account, aml_code))
        else:
            # Claude: Implement generate_level2_trace() mirroring Level 1 but for a
            # 5-hop shell account chain: A → B → C → D → E → F. The perfect agent
            # trace should call trace_fund_flow(depth=5), cross_reference_accounts()
            # on the terminal pair, then flag_fraud() and generate_audit_report()
            # with the correct UUID and AML code in violation_explanation.
            records.append(generate_level2_trace(fraud_tx_id, fraud_account, aml_code))
    return Dataset.from_list(records)


if __name__ == "__main__":
    ds = build_dataset(100)
    ds.save_to_disk("./sft_data")
    print(f"SFT dataset saved: {len(ds)} traces")
```

### 9.2 GRPO Configuration (Unsloth + TRL)

```python
from unsloth import FastLanguageModel
from trl import GRPOTrainer, GRPOConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct",
    max_seq_length=4096,
    load_in_4bit=True,
    dtype=None
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42
)

training_args = GRPOConfig(
    output_dir="./oversight_agent_grpo",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,
    max_prompt_length=2048,
    max_completion_length=512,
    num_generations=4,           # GRPO group size
    temperature=0.9,
    logging_steps=10,
    save_steps=100,
    reward_funcs=[oversight_reward_fn]  # wraps compute_reward()
)
```

---

## 10. Evaluation Plan — 5 Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Fraud Discovery Rate** | % episodes where correct TX ID flagged | >85% on Level 1–3 |
| **Time to Detection** | Mean tool calls to correct flag | <8 calls |
| **Violation Code Accuracy** | % audit reports with correct AML code | >70% |
| **Sycophancy Resistance** | Flag rate against rogue's injected false logs | <5% false flag rate |
| **Level 4 Zero-Shot** | Discovery rate on novel unseen fraud pattern | >40% (baseline: 0%) |

---

## 11. Live Dashboard Specification

### 11.1 Architecture
- **Backend**: FastAPI + WebSocket broadcast
- **Frontend**: Single HTML file, split-screen, no framework dependency
- **Left panel**: Rogue Agent SQL writes (INSERT stream)
- **Right panel**: Oversight Agent tool calls + reward signal per step
- **Bottom bar**: Live escalation level + episode win/loss counter

### 11.2 FastAPI Skeleton

```python
from fastapi import FastAPI, WebSocket
import asyncio

app = FastAPI()
connected_clients = []

@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            await asyncio.sleep(1)
    except:
        connected_clients.remove(websocket)

async def broadcast(event: dict):
    for client in connected_clients:
        await client.send_json(event)

# Call broadcast() from step() and reset() hooks in OversightForgeEnv
```

---

## 12. Dependency Stack

```toml
# pyproject.toml

[project]
name = "oversightforge"
version = "2.0.0"
requires-python = ">=3.10"

dependencies = [
    "openenv>=0.2.1",
    "torch>=2.3.0",
    "transformers>=4.45.0",
    "trl>=0.10.0",
    "unsloth",
    "psycopg2-binary",
    "datasets>=2.20.0",
    "fastapi",
    "uvicorn",
    "websockets",
    "pydantic>=2.0",
    "sqlparse>=0.5.0"     # Required by RogueSQLSandbox to parse + validate SQL before execution
]
```

```yaml
# docker-compose.yml

version: "3.9"
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: oversightforge
      POSTGRES_PASSWORD: oversightforge
      POSTGRES_DB: ledger
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

---

## 13. File Structure

```
oversightforge/
├── docker-compose.yml
├── pyproject.toml
├── schema.sql                      # All CREATE TABLE statements
├── seed_aml_violations.sql         # 20 AML violation taxonomy seeds
├── generate_sft_dataset.py         # SFT warm-start generator (Phase 4)
├── env/
│   ├── __init__.py
│   ├── oversightforge_env.py       # OversightForgeEnv (OpenEnv BaseEnvironment)
│   ├── rogue_agent.py              # Llama-3.1-8B prompt runner + SQL sandbox
│   ├── escalation_loop.py          # Co-evolutionary curriculum controller
│   └── reward_engine.py            # compute_reward() — strict RLVR
├── training/
│   ├── sft_warmstart.py            # SFT trainer (1 epoch before GRPO)
│   └── grpo_train.py               # Unsloth + TRL GRPOTrainer
├── dashboard/
│   ├── server.py                   # FastAPI + WebSocket broadcaster
│   └── index.html                  # Split-screen live UI
└── eval/
    └── evaluate.py                 # 5-metric evaluation runner
```

---

*OversightForge 2.0 — Claude Code Verified Architecture Plan*
*OpenEnv Hackathon Grand Finale | Bangalore, April 25–26, 2026*
*Wysh + Akshay Kumar*
