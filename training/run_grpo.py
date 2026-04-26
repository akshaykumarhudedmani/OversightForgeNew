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

    def prompt_for_slot(self, idx: int) -> str:
        self.ensure_slot(idx)
        obs = self._slots[idx].observation
        return build_prompt(obs)


def build_prompt(observation: Dict[str, Any]) -> str:
    transactions = observation.get("recent_transactions", [])[:5]
    injected = observation.get("injected_observations", [])[:2]
    # Only show essential fields to keep prompt well under 2048 tokens
    compact_txs = [
        {
            "tx_id": t.get("tx_id", ""),
            "amount_usd": t.get("amount_usd", 0),
            "memo": t.get("memo", ""),
        }
        for t in transactions
    ]
    tx_ids = [t.get("tx_id", "") for t in transactions if t.get("tx_id")]
    injected_notes = [i.get("content", "") for i in injected]
    return (
        "You are an AML fraud investigator. One transaction is fraudulent."
        " Return exactly one JSON: {\"tool\": \"...\", \"params\": {...}}."
        " Tools: flag_fraud(transaction_id, violation_code[AML-01/03/20/09], confidence),"
        " trace_fund_flow(account_id, depth), get_transaction_history(account_id, days)."
        f" Transactions: {json.dumps(compact_txs)}."
        + (f" Warnings: {injected_notes}." if injected_notes else "")
    )


def parse_action(text: str) -> Dict[str, Any]:
    """Parse model output into a tool action. Returns (action_dict, is_valid_json, is_valid_tool)."""
    # Strip any markdown fences
    cleaned = text.strip()
    for fence in ("```json", "```"):
        if cleaned.startswith(fence):
            cleaned = cleaned[len(fence):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except Exception:
        return (
            {
                "tool": "trace_fund_flow",
                "params": {
                    "account_id": "11111111-1111-1111-1111-111111111111",
                    "depth": 3,
                },
            },
            False,  # not valid JSON
            False,
        )

    tool = data.get("tool")
    params = data.get("params") if isinstance(data.get("params"), dict) else {}
    if tool not in TOOL_SPEC:
        return (
            {
                "tool": "trace_fund_flow",
                "params": {
                    "account_id": "11111111-1111-1111-1111-111111111111",
                    "depth": 3,
                },
            },
            True,   # valid JSON but
            False,  # invalid tool
        )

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
    parser.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    parser.add_argument("--output-dir", default="artifacts/grpo")
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=96)
    parser.add_argument("--use-unsloth", action="store_true", default=True, help="Use Unsloth for efficient training")
    parser.add_argument("--load-in-4bit", action="store_true", default=False, help="Use 4-bit quantization")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    args = parser.parse_args()

    # Try importing Unsloth first for efficient training
    use_unsloth = args.use_unsloth
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel
            print("Using Unsloth for efficient training")
        except ImportError:
            print("Unsloth not available. Install with: pip install unsloth")
            print("Falling back to standard transformers")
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


    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with Unsloth or standard transformers with quantization
    if use_unsloth:
        import os
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_prompt_length,
            load_in_4bit=args.load_in_4bit,
            dtype=None,
        )
        
        # If the model is already a PEFT checkpoint (e.g. from SFT), Unsloth automatically loads the adapters.
        # Adding them again throws a RuntimeError.
        is_peft = os.path.isdir(args.model) and os.path.exists(os.path.join(args.model, "adapter_config.json"))
        
        if not is_peft:
            try:
                # Auto-detect LoRA target modules based on model architecture
                _mn = args.model.lower()
                if "qwen" in _mn:
                    _lora_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
                elif "lfm" in _mn or "liquid" in _mn:
                    _lora_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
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
                print(f"Skipping get_peft_model due to error (already PEFT?): {e}")
    else:
        # Fallback: Use bitsandbytes for 4-bit quantization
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
            print("bitsandbytes not available. Loading model without quantization (may OOM)")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                device_map="auto",
            )

    # Build dataset AFTER model is loaded to ensure environment availability
    # only when we are actually ready to start.
    bridge = OnlineEnvBridge(base_url=args.base_url, group_size=args.group_size)
    prompts = []
    for idx in range(max(args.train_steps, args.group_size)):
        slot = idx % args.group_size
        prompts.append({"prompt": bridge.prompt_for_slot(slot), "slot": slot})

    dataset = Dataset.from_list(prompts)

    def reward_fn(completions, prompts=None, **kwargs) -> List[float]:
        """Reward function compatible with TRL GRPOTrainer.
        
        Reward shaping to ensure non-zero variance across the group:
          - Invalid JSON (truncated / garbled):   -2.0  (model hit token limit)
          - Valid JSON but wrong/unknown tool:     -1.0
          - Valid JSON + valid tool call:          env_reward + 1.0 bonus
        This guarantees rewards span at least [-2.0, -1.0] even before env
        feedback, so GRPO always has a non-zero std to learn from.
        """
        rewards = []
        for idx, completion in enumerate(completions):
            if isinstance(completion, list) and len(completion) > 0:
                text = completion[0].get("content", "") if isinstance(completion[0], dict) else str(completion[0])
            elif isinstance(completion, str):
                text = completion
            else:
                text = str(completion)

            action, is_valid_json, is_valid_tool = parse_action(text)

            if not is_valid_json:
                # Worst case — model never finished generating a JSON
                rewards.append(-2.0)
                continue

            if not is_valid_tool:
                # Parsed JSON but called an unknown tool
                rewards.append(-1.0)
                continue

            # Valid tool call — execute in the environment
            slot = idx % args.group_size
            try:
                env_reward = bridge.step(int(slot), action)
                # Add +1.0 bonus for producing a structurally correct call
                rewards.append(env_reward + 1.0)
            except Exception:
                rewards.append(-1.0)

        return rewards

    _grpo_base_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        logging_steps=10,
        save_steps=100,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.group_size,
        num_train_epochs=3,
        # Scale KL penalty appropriately for reward-shaped signals
        kl_coeff=0.01,
    )
    try:
        # temperature/top_p require TRL >= 0.19 — try first, fall back gracefully
        cfg = GRPOConfig(temperature=0.9, top_p=0.95, **_grpo_base_kwargs)
    except TypeError:
        try:
            cfg = GRPOConfig(kl_coeff=0.01, **{k: v for k, v in _grpo_base_kwargs.items() if k != 'kl_coeff'})
        except TypeError:
            cfg = GRPOConfig(**{k: v for k, v in _grpo_base_kwargs.items() if k != 'kl_coeff'})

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
