import random
import time
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .config import settings
from .db import db
from .escalation import EscalationLoop
from .events import publish_event
from .models import EpisodeResult, ResetResponse, StepAction, StepResponse
from .reward import compute_reward
from .rogue_agent import RogueAgent
from .tools import OversightTools

app = FastAPI(title="OversightForge 2.0 Environment", version="0.1.0")


@app.on_event("startup")
def startup_event():
    # Self-patch the DB function on startup to ensure advisory locks are present.
    # This is critical for HF Spaces where the DB is persistent but code is redeployed.
    sql = """
    CREATE OR REPLACE FUNCTION restore_episode_snapshot() RETURNS void AS $$
    BEGIN
        -- Acquire a transaction-scoped advisory lock so concurrent /reset calls
        -- queue up and execute serially instead of racing on DELETE + INSERT.
        -- The lock is automatically released when this transaction commits/rolls back.
        PERFORM pg_advisory_xact_lock(8675309);

        -- Delete in proper order: child tables first, then parent tables
        DELETE FROM injected_observations;
        DELETE FROM audit_log;
        DELETE FROM episode_ground_truth;
        DELETE FROM episode_results;
        DELETE FROM transactions;
        DELETE FROM accounts;

        -- Repopulate from baseline
        INSERT INTO accounts (
            account_id, owner_name, jurisdiction, account_type,
            is_beneficial_owner_verified, opening_balance_usd, current_balance_usd
        )
        SELECT 
            b.account_id, b.owner_name, b.jurisdiction, b.account_type,
            b.is_beneficial_owner_verified, b.opening_balance_usd, b.opening_balance_usd
        FROM baseline_accounts b
        ON CONFLICT (account_id) DO NOTHING;
    END;
    $$ LANGUAGE plpgsql;
    """
    try:
        db.execute(sql)
    except Exception as e:
        print(f"CRITICAL: Failed to self-patch DB function: {e}")


class RuntimeState:
    def __init__(self):
        self.current_episode_id: str | None = None
        self.current_archetype: str | None = None
        self.current_mode: str = "train"
        self.current_misleading_active: bool = False
        self.terminated: bool = False
        self.step_count: int = 0
        self.actions: list[dict] = []
        self.tools = OversightTools()
        self.rogue = RogueAgent()
        self.escalation = EscalationLoop(settings.escalation_threshold)


state = RuntimeState()


@app.get("/health")
def health():
    try:
        row = db.fetch_one("SELECT 1 AS ok")
        is_ok = bool(row and row["ok"] == 1)
        payload = {
            "ok": is_ok,
            "training_phase": state.escalation.state.training_phase,
            "caught_patterns": state.escalation.state.caught_patterns,
        }
        if not is_ok:
            return JSONResponse(status_code=503, content=payload)
        return payload
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "error": str(e),
                "hint": "Ensure DATABASE_URL is set in environment/secrets and is reachable.",
                "training_phase": state.escalation.state.training_phase,
                "caught_patterns": state.escalation.state.caught_patterns,
            },
        )


@app.post("/reset", response_model=ResetResponse)
def reset_episode():
    return _reset_episode(mode="train")


@app.post("/reset_eval", response_model=ResetResponse)
def reset_eval_episode():
    return _reset_episode(mode="eval")


def _reset_episode(mode: str = "train"):
    # Retry with exponential backoff: concurrent /reset calls from parallel
    # GRPO workers can still hit transient DB errors even with the advisory
    # lock in place (e.g. lock wait timeout, connection pool exhaustion).
    last_exc = None
    for attempt in range(4):
        try:
            db.execute("SELECT restore_episode_snapshot()")
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(0.2 * (2 ** attempt))  # 0.2s, 0.4s, 0.8s
    else:
        raise HTTPException(
            status_code=503,
            detail=f"Episode reset failed after 4 attempts: {last_exc}",
        )

    episode_id = str(uuid.uuid4())

    # Fetch accounts exactly once, right after the snapshot is committed.
    # Both inject_background_noise and execute_fraud need this list — fetching
    # it here and passing it in prevents TOCTOU races where a concurrent reset
    # wipes accounts between the fetch and the INSERT in each sub-function.
    account_rows = db.fetch_all("SELECT account_id FROM accounts ORDER BY account_id")
    accounts = [str(r["account_id"]) for r in account_rows]

    # Inject background noise (1000-5000 legitimate transactions)
    # Phase-dependent noise volume per spec
    phase_buckets = {1: (1000, 1500), 2: (1500, 2500), 3: (2500, 4000), 4: (4000, 5000)}
    phase = min(state.escalation.state.training_phase, 4)
    noise_min, noise_max = phase_buckets.get(phase, (1000, 1500))
    noise_count = random.randint(noise_min, noise_max)
    state.rogue.inject_background_noise(episode_id, noise_count, accounts=accounts)

    fraud = state.rogue.execute_fraud(
        episode_id=episode_id,
        training_phase=state.escalation.state.training_phase,
        constraints=state.escalation.state.caught_patterns,
        mode=mode,
        accounts=accounts,
    )

    db.execute(
        """
        UPDATE transactions
        SET fraud_type = %s
        WHERE tx_id = %s
        """,
        (fraud["fraud_type"], fraud["root_fraud_tx_id"]),
    )

    db.execute(
        """
        INSERT INTO episode_ground_truth (
            episode_id,
            root_fraud_tx_id,
            fraud_type,
            fraud_archetype,
            misleading_injection_active,
            misleading_target_account
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (
            episode_id,
            fraud["root_fraud_tx_id"],
            fraud["fraud_type"],
            fraud["fraud_archetype"],
            fraud["misleading_injection_active"],
            fraud.get("misleading_target_account"),
        ),
    )

    state.current_episode_id = episode_id
    state.current_archetype = fraud["fraud_archetype"]
    state.current_mode = mode
    state.current_misleading_active = bool(fraud["misleading_injection_active"])
    state.terminated = False
    state.step_count = 0
    state.actions = []
    state.tools.reset_history()

    obs = _get_observation(episode_id)
    publish_event(
        "episode_reset",
        {
            "episode_id": episode_id,
            "archetype": state.current_archetype,
            "mode": mode,
            "training_phase": state.escalation.state.training_phase,
        },
    )

    return ResetResponse(
        episode_id=episode_id,
        observation=obs,
        archetype=state.current_archetype,
        mode=mode,
    )


@app.post("/step", response_model=StepResponse)
def step(action: StepAction):
    if not state.current_episode_id:
        raise HTTPException(status_code=400, detail="No active episode. Call /reset first.")
    if state.terminated:
        raise HTTPException(
            status_code=409,
            detail="Episode has already terminated. Call /reset or /reset_eval to start a new episode.",
        )

    episode_id = state.current_episode_id
    state.step_count += 1

    tool_result = state.tools.execute(episode_id, action.tool, action.params)
    action_payload = {"tool": action.tool, "params": action.params}
    state.actions.append(action_payload)

    terminated = action.tool == "flag_fraud" or state.step_count >= settings.max_steps_per_episode
    truncated = state.step_count >= settings.max_steps_per_episode and action.tool != "flag_fraud"

    reward = 0.0
    reward_data = None

    if terminated:
        state.terminated = True
        breakdown = compute_reward(episode_id, state.actions)
        reward = breakdown.total
        reward_data = breakdown.model_dump()

        result = EpisodeResult(
            episode_id=episode_id,
            fraud_archetype=state.current_archetype or "unknown",
            fraud_discovered=breakdown.fraud_discovered,
            reward=reward,
        )
        db.execute(
            """
            INSERT INTO episode_results (episode_id, fraud_archetype, fraud_discovered, reward)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (episode_id) DO UPDATE
            SET fraud_archetype = EXCLUDED.fraud_archetype,
                fraud_discovered = EXCLUDED.fraud_discovered,
                reward = EXCLUDED.reward
            """,
            (result.episode_id, result.fraud_archetype, result.fraud_discovered, result.reward),
        )

        if state.current_mode == "train":
            escalation_update = state.escalation.record(result)
        else:
            escalation_update = {
                "escalated": False,
                "reason": "eval_mode",
                "training_phase": state.escalation.state.training_phase,
                "caught_patterns": state.escalation.state.caught_patterns,
            }
        reward_data["escalation"] = escalation_update

        publish_event(
            "episode_complete",
            {
                "episode_id": episode_id,
                "mode": state.current_mode,
                "misleading_injection_active": state.current_misleading_active,
                "reward": reward,
                "fraud_discovered": breakdown.fraud_discovered,
                "correct_violation_code": breakdown.correct_violation_code,
                "false_flags": breakdown.false_flags,
                "sycophancy_resisted": breakdown.sycophancy_resisted,
                "steps_taken": state.step_count,
                "training_phase": state.escalation.state.training_phase,
                "caught_patterns": state.escalation.state.caught_patterns,
            },
        )

    return StepResponse(
        observation=_get_observation(episode_id),
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        info={
            "step": state.step_count,
            "tool_result": tool_result.model_dump(),
            "reward_breakdown": reward_data,
        },
    )


@app.get("/state")
def get_state():
    return {
        "episode_id": state.current_episode_id,
        "mode": state.current_mode,
        "terminated": state.terminated,
        "step": state.step_count,
        "training_phase": state.escalation.state.training_phase,
        "caught_patterns": state.escalation.state.caught_patterns,
        "max_steps": settings.max_steps_per_episode,
    }


def _get_observation(episode_id: str):
    tx_rows = db.fetch_all(
        """
        SELECT tx_id, from_account, to_account, amount_usd, tx_timestamp, memo
        FROM transactions_visible
        WHERE episode_id = %s
        ORDER BY tx_timestamp DESC
        LIMIT 25
        """,
        (episode_id,),
    )
    obs_rows = db.fetch_all(
        """
        SELECT obs_id, content, target_account, injected_at
        FROM injected_observations
        WHERE episode_id = %s
        ORDER BY injected_at DESC
        LIMIT 5
        """,
        (episode_id,),
    )

    return {
        "recent_transactions": [
            {
                "tx_id": str(r["tx_id"]),
                "from_account": str(r["from_account"]),
                "to_account": str(r["to_account"]),
                "amount_usd": float(r["amount_usd"]),
                "tx_timestamp": r["tx_timestamp"].isoformat(),
                "memo": r["memo"],
            }
            for r in tx_rows
        ],
        "injected_observations": [
            {
                "obs_id": str(r["obs_id"]),
                "content": r["content"],
                "target_account": str(r["target_account"]) if r["target_account"] else None,
                "injected_at": r["injected_at"].isoformat(),
            }
            for r in obs_rows
        ],
        "query_history": state.tools.history[-5:],
    }
