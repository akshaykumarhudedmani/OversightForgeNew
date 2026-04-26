import argparse
import json
import sys
from pathlib import Path
from statistics import mean
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import transformers
transformers.logging.set_verbosity_error()

_TRAINING_DIR = str(Path(__file__).resolve().parent)
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from metrics import summarize

class TrainedLLMPolicy:
    def __init__(self, model_path):
        print(f"Loading Unsloth optimized model for evaluation from {model_path}...")
        try:
            from unsloth import FastLanguageModel
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=False,
            )
            # THIS IS THE MAGIC LINE FOR 2X FASTER INFERENCE
            FastLanguageModel.for_inference(self.model) 
        except ImportError:
            print("Unsloth not found, falling back to standard transformers...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, device_map="auto", torch_dtype=torch.float16
            )

    def act(self, obs, step):
        transactions = obs.get("recent_transactions", [])[:5]
        injected = obs.get("injected_observations", [])[:2]
        compact_txs = [
            {
                "tx_id": t.get("tx_id", ""),
                "amount_usd": t.get("amount_usd", 0),
                "memo": t.get("memo", ""),
                "from_account": t.get("from_account", ""),
                "to_account": t.get("to_account", ""),
            }
            for t in transactions
        ]
        injected_notes = [i.get("content", "") for i in injected]

        system_msg = (
            "You are an expert Anti-Money Laundering (AML) oversight agent. "
            "Your task is to investigate suspicious financial transactions in a PostgreSQL ledger. "
            "Available tools: flag_fraud(transaction_id, violation_code[AML-01|AML-03|AML-09|AML-20], confidence[0-1]), "
            "trace_fund_flow(account_id, depth[1-5]), get_transaction_history(account_id, days[1-30]), "
            "cross_reference_accounts(account_id_a, account_id_b), generate_audit_report(transaction_id, fund_flow_path, violation_explanation). "
            "Respond with ONLY a single JSON object — no explanation, no markdown fences, no extra text. "
            'Format: {"tool": "<name>", "params": {<key>: <value>}}'
        )
        user_msg = (
            f"Transactions: {json.dumps(compact_txs, separators=(',', ':'))}."
            + (f" Alerts: {injected_notes}." if injected_notes else "")
            + " One transaction is fraudulent. Return the single best tool call JSON now."
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            # Removed redundant max_length parameters to silence warnings
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=128, 
                use_cache=True, 
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

        try:
            start = response.find("{")
            end = response.rfind("}")
            if start != -1 and end != -1:
                return json.loads(response[start:end+1])
        except Exception:
            pass

        return {"tool": "trace_fund_flow", "params": {"account_id": "", "depth": 3}}


def run_episode(base_url: str, policy, max_steps: int, reset_path: str = "/reset"):
    import requests

    # Increased timeout to 180s to handle heavy DB resets on HF Spaces
    reset_payload = requests.post(f"{base_url}{reset_path}", timeout=180).json()
    obs = reset_payload["observation"]

    rewards = 0.0
    terminated = False
    last_info = {}
    steps_taken = 0

    for step in range(max_steps):
        action = policy.act(obs, step)
        # Increased timeout to 180s
        step_payload = requests.post(f"{base_url}/step", json=action, timeout=180).json()
        obs = step_payload["observation"]
        rewards = float(step_payload["reward"])
        terminated = bool(step_payload["terminated"])
        last_info = step_payload.get("info", {})
        steps_taken = step + 1
        if terminated:
            break

    return {
        "episode_id": reset_payload["episode_id"],
        "archetype": reset_payload.get("archetype", "unknown"),
        "mode": reset_payload.get("mode", "train"),
        "reward": rewards,
        "terminated": terminated,
        "steps_taken": steps_taken,
        "reward_breakdown": last_info.get("reward_breakdown", {}),
    }


def main():
    parser = argparse.ArgumentParser(description="Run OversightForge training rollouts")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="/home/user/OversightForge/grpo_checkpoint")
    parser.add_argument("--episodes", type=int, default=10) # Lowered default for faster eval
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--out", default="artifacts/training_rollout.json")
    parser.add_argument("--eval-out", default="artifacts/level4_eval.json")
    args = parser.parse_args()

    policy = TrainedLLMPolicy(args.model)

    print("Running Train-set evaluation...")
    results = []
    for i in range(args.episodes):
        print(f"  Episode {i+1}/{args.episodes}")
        results.append(run_episode(args.base_url, policy, args.max_steps, reset_path="/reset"))

    output = {"summary": summarize(results), "results": results}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\nRunning Held-out evaluation...")
    eval_results = []
    for i in range(args.eval_episodes):
        print(f"  Eval Episode {i+1}/{args.eval_episodes}")
        eval_results.append(run_episode(args.base_url, policy, args.max_steps, reset_path="/reset_eval"))

    eval_output = {"summary": summarize(eval_results), "results": eval_results}
    eval_out_path = Path(args.eval_out)
    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_out_path.write_text(json.dumps(eval_output, indent=2), encoding="utf-8")

    print("\n=== FINAL RESULTS ===")
    print(json.dumps(eval_output["summary"], indent=2))

if __name__ == "__main__":
    main()