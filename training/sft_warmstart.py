"""
sft_warmstart.py
SFT warm-start trainer for OversightForge.

Run this BEFORE run_grpo.py to provide expert demonstrations.
Without SFT warm-start, GRPO will flatline on random exploration.
"""

import argparse
import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


def format_messages_for_training(example):
    """Format conversation messages into training text."""
    messages = example.get("messages", [])
    if not messages:
        return {"text": ""}

    formatted = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            formatted += f"<|system|>\n{content}\n"
        elif role == "user":
            formatted += f"<|user|>\n{content}\n"
        elif role == "assistant":
            formatted += f"<|assistant|>\n{content}\n"
        elif role == "tool":
            formatted += f"<|tool|>\n{content}\n"

    formatted += "<|endoftext|>"
    return {"text": formatted}


def main():
    parser = argparse.ArgumentParser(description="SFT warm-start trainer for OversightForge")
    parser.add_argument("--dataset", default="./sft_data", help="Path to SFT dataset")
    parser.add_argument("--model", default="unsloth/Qwen2.5-7B-Instruct", help="Base model")
    parser.add_argument("--output-dir", default="./sft_checkpoint", help="Output checkpoint directory")
    parser.add_argument("--num-epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--gradient-accumulation", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--use-unsloth", action="store_true", default=True, help="Use Unsloth for efficient training")
    parser.add_argument("--load-in-4bit", action="store_true", default=True, help="Use 4-bit quantization")
    args = parser.parse_args()

    print(f"Loading SFT dataset from {args.dataset}...")
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found at {args.dataset}")
        print("Generate it first with: python training/generate_sft_dataset.py")
        return

    dataset = load_from_disk(args.dataset)
    print(f"Loaded {len(dataset)} training examples")

    # Format dataset for training
    print("Formatting messages for training...")
    dataset = dataset.map(format_messages_for_training)

    # Try to use Unsloth for efficient training
    use_unsloth = args.use_unsloth
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel
            print("Using Unsloth for efficient training")
        except ImportError:
            print("Unsloth not available. Install with: pip install unsloth")
            print("Falling back to standard transformers")
            use_unsloth = False

    print(f"Loading model {args.model}...")

    if use_unsloth:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=args.load_in_4bit,
            dtype=None,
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
            random_state=42,
        )
    else:
        # Fallback to standard transformers with quantization
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=args.load_in_4bit,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                quantization_config=bnb_config if args.load_in_4bit else None,
                device_map="auto",
                torch_dtype=torch.float16,
            )
        except ImportError:
            print("bitsandbytes not available. Loading without quantization (may OOM)")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                device_map="auto",
                torch_dtype=torch.float16,
            )

    # Tokenize dataset
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_seq_length,
            padding="max_length",
        )

    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # Use SFTTrainer from TRL for proper SFT training
    try:
        from trl import SFTTrainer, SFTConfig
        print("Using TRL SFTTrainer for SFT training")

        training_args = SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.num_epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            max_seq_length=args.max_seq_length,
            dataset_text_field="text",
            logging_steps=10,
            save_steps=50,
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
        )
    except ImportError:
        print("TRL not available. Falling back to standard Trainer")
        from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.num_epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            logging_steps=10,
            save_steps=50,
            save_total_limit=2,
            fp16=not use_unsloth,
            remove_unused_columns=False,
            report_to="none",
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    print(f"\nStarting SFT training for {args.num_epochs} epoch(s)...")
    print(f"Output directory: {args.output_dir}")

    # Train
    trainer.train()

    # Save final model
    print(f"\nSaving checkpoint to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("\nSFT warm-start complete!")
    print(f"Checkpoint saved to: {args.output_dir}")
    print("\nNext step: Run GRPO training with the warm-started model:")
    print(f"  python training/run_grpo.py --model {args.output_dir}")


if __name__ == "__main__":
    main()
