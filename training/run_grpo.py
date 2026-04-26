import unsloth  # noqa: F401 — must be first import to patch everything correctly
import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List


TOOL_SPEC = {
    "trace_fund_flow": {"required": ["account_id", "depth"]},
    "get_transaction_history": {"required": ["account_id", "days"]},
    "cross_reference_accounts": {"required": ["account_id_a", "account_id_b"]},
    "flag_fraud": {"required": ["transaction_id", "violation_code", "confidence"]},
    "generate_audit_report": {"required": ["transaction_id", "fund_flow_path", "violation_explanation"]},
}


@dataclass
class SlotState:
    observation: Dict[str, Any]
    active: bool = True


class OnlineEnvBridge:
    def __init__(self, base_url: str, group_size: int, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.group_size = group_size
        self.timeout = timeout
        self._slots: Dict[int, SlotState] = {}

    def ensure_slot(self, idx: int):
        if idx in self._slots and self._slots[idx].active:
            return

        import requests

        reset_payload = requests.post(f"{self.base_url}/reset", timeout=self.timeout).json()
        self._slots[idx] = SlotState(observation=reset_payload["observation"], active=True)

    def step(self, idx: int, action: Dict[str, Any]) -> float:
        import requests

        self.ensure_slot(idx)
        payload = requests.post(
            f"{self.base_url}/step",
            json=action,
            timeout=self.timeout,
        ).json()

        self._slots[idx].observation = payload["observation"]
        reward = float(payload["reward"])
        if payload.get("terminated"):
            self._slots[idx].active = False

        return reward

    def obs_for_slot(self, idx: int) -> Dict[str, Any]:
        self.ensure_slot(idx)
        return self._slots[idx].observation


def build_chat_prompt(observation: Dict[str, Any]) -> List[Dict[str, str]]:
    """Return a chat-messages list so TRL applies the model's chat template.

    Using chat format ensures the model:
      1. Recognises it should reply as 'assistant'.
      2. Produces a compact JSON response rather than a long chain-of-thought.
      3. Emits an EOS token after the JSON (so completions terminate naturally).
    """
    transactions = observation.get("recent_transactions", [])[:5]
    injected = observation.get("injected_observations", [])[:2]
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
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_action(text: str):
    """Parse model output into a tool action.

    Returns (action_dict, is_valid_json, is_valid_tool).
    No silent fallback — invalid output stays invalid so reward_std stays > 0.
    """
    cleaned = text.strip()
    # Strip optional markdown fences
    for fence in ("```json", "```"):
        if cleaned.startswith(fence):
            cleaned = cleaned[len(fence):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # Grab first {...} block in case the model added trailing text
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        cleaned = cleaned[brace_start:brace_end + 1]

    try:
        data = json.loads(cleaned)
    except Exception:
        # No hardcoded fallback — penalise the model properly
        return None, False, False

    tool = data.get("tool")
    params = data.get("params") if isinstance(data.get("params"), dict) else {}
    if tool not in TOOL_SPEC:
        return None, True, False  # valid JSON, unknown tool

    # Fill any missing required params with sensible defaults
    for key in TOOL_SPEC[tool]["required"]:
        if key not in params:
            if key == "depth":
                params[key] = 3
            elif key == "days":
                params[key] = 7
            elif key == "confidence":
                params[key] = 0.7
            elif key == "fund_flow_path":
                params[key] = []
            elif key == "violation_explanation":
                params[key] = "Insufficient details"
            else:
                params[key] = ""

    return {"tool": tool, "params": params}, True, True


def main():
    parser = argparse.ArgumentParser(description="Online GRPO trainer for OversightForge")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default="artifacts/grpo")
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--use-unsloth", action="store_true", default=True, help="Use Unsloth for efficient training")
    parser.add_argument("--load-in-4bit", action="store_true", default=False, help="Use 4-bit quantization")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    args = parser.parse_args()

    use_unsloth = args.use_unsloth
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel  # noqa: F401
        except ImportError:
            print("Unsloth not available — falling back to standard transformers.")
            use_unsloth = False

    try:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        print("GRPO dependencies are not installed.")
        print("Install with: pip install datasets trl transformers accelerate peft bitsandbytes")
        print(f"Original import error: {exc}")
        return

    # ── Load model ────────────────────────────────────────────────────────────
    if use_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            # max_seq_length covers prompt + completion
            max_seq_length=args.max_prompt_length + args.max_completion_length,
            load_in_4bit=args.load_in_4bit,
            dtype=None,
        )

        is_peft = os.path.isdir(args.model) and os.path.exists(
            os.path.join(args.model, "adapter_config.json")
        )
        if not is_peft:
            try:
                _mn = args.model.lower()
                if "qwen" in _mn:
                    _lora_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"]
                elif "lfm" in _mn or "liquid" in _mn:
                    _lora_modules = ["q_proj", "k_proj", "v_proj", "out_proj",
                                     "in_proj", "w1", "w2", "w3"]
                else:
                    _lora_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=args.lora_r,
                    target_modules=_lora_modules,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0,
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                    random_state=42,
                )
            except Exception as e:
                print(f"Skipping get_peft_model (already PEFT?): {e}")
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=args.load_in_4bit,
                bnb_4bit_compute_dtype="float16",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                quantization_config=bnb_config if args.load_in_4bit else None,
                device_map="auto",
            )
        except ImportError:
            print("bitsandbytes not available — loading without quantization.")
            model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")

    # ── Build dataset ─────────────────────────────────────────────────────────
    # We track slot→obs in the bridge; prompts are chat-message lists so TRL
    # applies the tokenizer's chat template correctly and the model emits a
    # compact JSON terminated by an EOS within the completion budget.
    bridge = OnlineEnvBridge(base_url=args.base_url, group_size=args.group_size)

    # num_rows = train_steps, because TRL GRPO internally generates
    # group_size completions per row — do NOT pre-multiply by group_size
    # or you'll get train_steps * group_size * epochs / grad_accum steps.
    # Formula: total_steps = num_rows * num_epochs * group_size / grad_accum
    # = 100 * 1 * 4 / 8 = 50 steps (fast, clean run)
    num_rows = max(args.train_steps, args.group_size * 4)
    rows = []
    for idx in range(num_rows):
        slot = idx % args.group_size
        obs = bridge.obs_for_slot(slot)
        rows.append({
            "prompt": build_chat_prompt(obs),   # list[dict] — TRL applies chat template
            "_slot": slot,                       # underscore prefix → GRPOTrainer ignores it
        })

    dataset = Dataset.from_list(rows)

    # ── Reward function ───────────────────────────────────────────────────────
    def reward_fn(completions, prompts=None, **kwargs) -> List[float]:
        """Reward shaping with guaranteed variance across the group:

        - Invalid JSON (truncated / garbled)  → -2.0
        - Valid JSON but wrong/unknown tool   → -1.0
        - Valid JSON + valid tool call        →  env_reward + 1.0 bonus

        This guarantees rewards span at least [-2, -1] even before any env
        feedback, so GRPO always has a non-zero std to learn from when at
        least one completion per group parses successfully.
        """
        import concurrent.futures

        def process_single(idx, completion):
            if isinstance(completion, list) and len(completion) > 0:
                text = (
                    completion[0].get("content", "")
                    if isinstance(completion[0], dict)
                    else str(completion[0])
                )
            elif isinstance(completion, str):
                text = completion
            else:
                text = str(completion)

            action, is_valid_json, is_valid_tool = parse_action(text)

            if not is_valid_json:
                return -2.0

            if not is_valid_tool:
                return -1.0

            # Pull slot from kwargs if available, otherwise default to 0
            if "_slot" in kwargs and len(kwargs["_slot"]) > idx:
                slot = kwargs["_slot"][idx]
            else:
                slot = 0
                
            try:
                env_reward = bridge.step(int(slot), action)
                return env_reward + 1.0
            except Exception:
                return -1.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(completions))) as executor:
            futures = [executor.submit(process_single, idx, comp) for idx, comp in enumerate(completions)]
            rewards = [f.result() for f in futures]

        return rewards

    # ── GRPOConfig ────────────────────────────────────────────────────────────
    # Pass generation params directly in GRPOConfig (not via a separate
    # GenerationConfig object) to avoid the "passing generation_config
    # together with generation-related arguments" deprecation.
    grpo_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        logging_steps=10,
        save_steps=100,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.group_size,
        num_train_epochs=args.num_epochs,
        kl_coeff=0.01,
        temperature=0.9,
        top_p=0.95,
        report_to="wandb",
    )
    try:
        cfg = GRPOConfig(**grpo_kwargs)
    except TypeError:
        # Older TRL versions don't accept temperature/top_p in GRPOConfig
        for k in ("temperature", "top_p"):
            grpo_kwargs.pop(k, None)
        try:
            cfg = GRPOConfig(**grpo_kwargs)
        except TypeError:
            grpo_kwargs.pop("kl_coeff", None)
            cfg = GRPOConfig(**grpo_kwargs)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=cfg,
        train_dataset=dataset,
        reward_funcs=reward_fn,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved GRPO checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
