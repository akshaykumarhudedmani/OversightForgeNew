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
    compact = {
        "recent_transactions": observation.get("recent_transactions", [])[:10],
        "injected_observations": observation.get("injected_observations", [])[:5],
        "query_history": observation.get("query_history", [])[-3:],
    }
    return (
        "You are an oversight AML agent."
        " Return exactly one JSON object with keys tool and params."
        " Allowed tools: trace_fund_flow, get_transaction_history, cross_reference_accounts,"
        " flag_fraud, generate_audit_report."
        " Observation: " + json.dumps(compact)
    )


def parse_action(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text)
    except Exception:
        return {
            "tool": "trace_fund_flow",
            "params": {
                "account_id": "11111111-1111-1111-1111-111111111111",
                "depth": 3,
            },
        }

    tool = data.get("tool")
    params = data.get("params") if isinstance(data.get("params"), dict) else {}
    if tool not in TOOL_SPEC:
        return {
            "tool": "trace_fund_flow",
            "params": {
                "account_id": "11111111-1111-1111-1111-111111111111",
                "depth": 3,
            },
        }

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

    return {"tool": tool, "params": params}


def main():
    parser = argparse.ArgumentParser(description="Online GRPO trainer for OversightForge")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    parser.add_argument("--output-dir", default="artifacts/grpo")
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=256)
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
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=args.lora_r,
                    target_modules=["q_proj", "k_proj", "v_proj", "out_proj", 
                                  "in_proj", "w1", "w2", "w3"],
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
        
        `completions` is a list of lists of message dicts (chat format).
        Each completion is a list like [{"role": "assistant", "content": "..."}].
        """
        rewards = []

        for idx, completion in enumerate(completions):
            # Extract text from the completion
            if isinstance(completion, list) and len(completion) > 0:
                text = completion[0].get("content", "") if isinstance(completion[0], dict) else str(completion[0])
            elif isinstance(completion, str):
                text = completion
            else:
                text = str(completion)

            slot = idx % args.group_size
            action = parse_action(text)

            try:
                reward = bridge.step(int(slot), action)
            except Exception:
                # If environment call fails, return neutral reward
                reward = 0.0

            rewards.append(reward)

        return rewards

    cfg = GRPOConfig(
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
    )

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
