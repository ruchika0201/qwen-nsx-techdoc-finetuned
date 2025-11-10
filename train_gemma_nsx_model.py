#!/usr/bin/env python3
"""
Advanced NSX Fine-Tuning for Gemma Models

This script implements best practices for fine-tuning Google Gemma models:
- Proper chat template formatting
- System prompts for context
- Enhanced LoRA configuration
- Optimal training parameters
- Instruction-formatted data

Usage:
    python3 train_gemma_nsx_model.py
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import torch
import os

MODEL_NAME = "google/gemma-2-2b-it"
DATA_FILE = "vmware-cloud-foundation-instruction.json"
OUTPUT_DIR = "./nsx_model_gemma"
MAX_LENGTH = 512

SYSTEM_PROMPT = """You are a VMware NSX and VCF technical expert with deep knowledge of network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology

"""

def main():
    print("="*80)
    print("GEMMA NSX FINE-TUNING FOR UNIVERSAL UNDERSTANDING")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Data: {DATA_FILE}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Max Length: {MAX_LENGTH}")
    print("="*80)
    
    print("\n[1/6] Loading Gemma model and tokenizer...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        print("  Using CUDA GPU with float16")
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
        print("  Using Apple MPS (Metal) with float32")
    else:
        device = "cpu"
        dtype = torch.float32
        print("  Using CPU with float32")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map=device,
        torch_dtype=dtype,
    )
    
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    
    print(f"✓ Model loaded: {MODEL_NAME}")
    print(f"✓ Device: {model.device}")
    
    print("\n[2/6] Configuring LoRA for Gemma...")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        
        r=32,
        lora_alpha=64,
        lora_dropout=0.1,
        
        bias="all",
        
        inference_mode=False
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ LoRA configured")
    print(f"  Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"  Total params: {total_params:,}")
    
    print(f"\n[3/6] Loading training data from {DATA_FILE}...")
    
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: {DATA_FILE} not found!")
        print("Please ensure the training data file exists.")
        return
    
    raw_data = load_dataset("json", data_files=DATA_FILE)
    
    def preprocess(sample):
        """
        Format data using Gemma's chat template
        Gemma doesn't support system role, so we prepend it to the user message
        """
        user_message = SYSTEM_PROMPT.strip() + "\n\n" + sample["prompt"]
        
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": sample["completion"]}
        ]
        
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False,
            add_generation_prompt=False
        )
        
        tokenized = tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
        )
        
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    print("  Tokenizing dataset with Gemma chat template...")
    data = raw_data.map(
        preprocess,
        remove_columns=raw_data["train"].column_names,
        desc="Tokenizing"
    )
    
    print(f"✓ Dataset prepared")
    print(f"  Training samples: {len(data['train']):,}")
    print(f"  Tokens per sample: {MAX_LENGTH}")
    
    print("\n[4/6] Configuring training parameters...")
    
    use_fp16 = device == "cuda"
    use_bf16 = False
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        
        num_train_epochs=12,
        learning_rate=3e-4,
        
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        
        optim="adamw_torch",
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        
        label_smoothing_factor=0.1,
        
        logging_steps=25,
        logging_first_step=True,
        
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        
        report_to="none",
        disable_tqdm=False,
        load_best_model_at_end=False,
    )
    
    print("✓ Training configured")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"  Total steps: ~{len(data['train']) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")
    
    print("\n[5/6] Starting training...")
    print("="*80)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        tokenizer=tokenizer,
    )
    
    trainer.train()
    
    print("="*80)
    print("✓ Training complete!")
    
    print(f"\n[6/6] Saving model to {OUTPUT_DIR}...")
    
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("✓ Model saved successfully!")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE - GEMMA MODEL READY!")
    print("="*80)
    print(f"\nModel location: {OUTPUT_DIR}")
    print("\nThis model should now understand:")
    print("  ✓ Exact training questions")
    print("  ✓ Paraphrased variations")
    print("  ✓ New questions about trained concepts")
    print("  ✓ Questions combining multiple concepts")
    print("  ✓ Different phrasings and terminology")
    print("\nNext steps:")
    print("  1. Test with: python3 interactive_test_gemma.py")
    print("  2. Try diverse questions not in training data")
    print("  3. Evaluate generalization performance")
    print("="*80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()

