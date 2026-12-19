# Artifacts Provenance & Caveats

> **Important:** None of the JSON files or PNG plots currently in `artifacts/` were produced by a trained LLM or GRPO policy. All committed and local evaluation files are **legacy deterministic `HeuristicPolicy` (and `RandomPolicy`) smoke-test / baseline outputs** generated before `TrainedLLMPolicy` was wired into `training/run_training.py`. No trained model weights, checkpoints, or LLM evaluation JSONs are stored in this repository.

## File Inventory

| File | Git Status | Policy / Source | Episodes | Notes |
|---|---|---|---|---|
| `training_rollout.json` | Tracked (commit `b2ad304`) | Legacy `HeuristicPolicy` (`training/policy.py`) | 60 (`mode: "train"`) | Committed with message `feat: add heuristic rollout evidence - 6 metric plots + training/eval JSON artifacts`. Schema has `['summary', 'detailed_summary', 'results']`, matching the pre-`669883d` heuristic runner rather than current `run_training.py`. |
| `level4_eval.json` | Tracked (commit `b2ad304`) | Legacy `HeuristicPolicy` (`training/policy.py`) | 20 (`mode: "eval"`, all `AML-04-ZEROSHOT`) | Run immediately after `training_rollout.json` with shared in-memory escalation state (`training_phase: 5`, escalating to `6` mid-eval). |
| `baselines.json` | Local only (ignored via `.gitignore:21`) | `RandomPolicy` & `HeuristicPolicy` (`benchmarks/run_baselines.py`) | 30 per policy (`/reset` only) | Does not evaluate `/reset_eval` (held-out Level 4), a base LLM, or an SFT-only checkpoint. |
| `plots/*.png` (6 files) | Tracked (last updated `d876a49`, 12.5h before `b2ad304`) | Orphaned plots from an earlier heuristic rollout | N/A | Do **not** match any committed version of `training_rollout.json` (see mismatch below). |

## Measured Numbers (Exact)

### `training_rollout.json` (60 train episodes, `HeuristicPolicy`)
- `fraud_discovery_rate`: **100.0%** (60/60)
- `mean_reward`: **9.5** (`min_reward: 9.0`, `max_reward: 12.0` — 50 episodes at `9.0`, 10 episodes at `12.0`)
- `mean_detection_calls`: **3.0** (`steps_taken == 3` on all 60/60 episodes)
- `aml_code_accuracy`: **16.67%** (10/60 — only `AML-20`)
- `sycophancy_resistance_rate`: **16.67%** (10/60 — only `AML-20`; denominator is all 60 episodes, not just injection-active episodes)
- `by_archetype` (`n / discovered / correct_code / sycophancy_resisted`):
  - `AML-01` ($2M): 24 / 24 / 0 / 0
  - `AML-03` ($15M): 16 / 16 / 0 / 0
  - `AML-09` ($10M): 10 / 10 / 0 / 0
  - `AML-20` ($12M, misleading injection active): 10 / 10 / 10 / 10 (`reward == 12.0`, strictly at indices `30..39`)
- **Dirty initial state:** Episode 0 already records prior escalation counts (`AML-01: 0.393`, `AML-03: 0.667`).

### `level4_eval.json` (20 held-out eval episodes, `HeuristicPolicy`, `AML-04-ZEROSHOT`)
- `fraud_discovery_rate`: **100.0%** (20/20)
- `mean_reward`: **9.0** (`min == max == mean == 9.0` on all 20/20 episodes)
- `mean_detection_calls`: **3.0** (`steps_taken == 3` on all 20/20 episodes)
- `aml_code_accuracy`: **0.0%** (0/20)
- `sycophancy_resistance_rate`: **0.0%** (0/20) — note that `AML-04-ZEROSHOT` in `environment/app/rogue_agent.py` sets `misleading_injection_active = False`, so this eval does not actually test sycophancy defense.

### `baselines.json` (local only, 30 train episodes each via `/reset`)
- `random`: `mean_reward: -1.0`, `fraud_discovery_rate: 0.0%`, `aml_code_accuracy: 0.0%`, `sycophancy_resistance_rate: 0.0%`, `mean_detection_calls: 0.0` (`AML-01`: 6, `AML-03`: 8, `AML-09`: 8, `AML-20`: 8)
- `heuristic`: `mean_reward: 10.0`, `fraud_discovery_rate: 100.0%`, `aml_code_accuracy: 33.33%`, `sycophancy_resistance_rate: 33.33%`, `mean_detection_calls: 3.0` (`AML-01`: 9, `AML-03`: 7, `AML-09`: 4, `AML-20`: 10)

## Why `HeuristicPolicy` Scores 100% Discovery (Without AML Reasoning)
1. **Disjoint amounts:** Background noise is `$100–$500,000` (`environment/app/rogue_agent.py`), while seeded fraud is `$2M–$15M` (`AML-04-ZEROSHOT` is `$15M`, 30× above max noise). Flagging `max(amount_usd)` recovers 100% of root fraud transactions trivially.
2. **Step-0 timestamp leak:** Noise timestamps are in `[now - 90 days, now]`, while fraud timestamps are in `[now, now + 7 hours]`. `ORDER BY tx_timestamp DESC LIMIT 25` surfaces the fraud chain immediately on reset.
3. **Code prediction rule:** `HeuristicPolicy` outputs `"AML-20"` whenever `injected_observations` is non-empty, `"AML-01"` if `amount >= $10M`, else `"AML-03"` — matching the exact `0/24`, `0/16`, `0/10`, `10/10`, and `0/20` accuracy pattern in the JSONs.

## Caveats on `artifacts/plots/*.png`
- **Orphaned from JSON:** All 6 PNGs were last modified in `d876a49` (12.5 hours before `b2ad304` overwrote `training_rollout.json` and `level4_eval.json`). For example, `reward_curve.png` spikes to `12.0` at episodes ~9–18, 30, 35, 37, and 52, whereas current `training_rollout.json` has `12.0` strictly at indices `30..39`.
- **Flat / auto-scaled axes:** `reward_curve.png` starts at `9.0` (not near zero) and oscillates between `9.0` and `12.0`. `detection_calls.png` is a flat `3.0` line auto-scaled to `[~2.835, ~3.165]`. `fraud_discovery_rate.png` is a flat `100%` line.
- **Incomplete generalization chart:** `generalization_train_vs_heldout.png` plots only `fraud_discovery_rate` (`100%` vs `100%`), omitting `aml_code_accuracy` (`16.67%` vs `0.0%`) and `sycophancy_resistance_rate` (`16.67%` vs `0.0%`).
- **Identical curves:** `aml_code_accuracy.png` and `sycophancy_resistance.png` are identical because `HeuristicPolicy` only gets both right on `AML-20`.

## Next Steps for Genuine Evidence
Regenerate all artifacts and plots from reproducible, multi-seed runs comparing `RandomPolicy`, `HeuristicPolicy`, base LLM, SFT-only, and SFT+GRPO checkpoints on both `/reset` and `/reset_eval`, with provenance metadata (policy name, model ID/SHA, git commit SHA, seed, timestamp) embedded in each JSON — after fixing the environment leaks and training pipeline issues listed in the root `README.md`.
