#!/usr/bin/env python3
"""
Advanced NSX Fine-Tuning for Universal Question Understanding

This script implements best practices for maximum generalization:
- System prompts for context
- Enhanced LoRA configuration
- Optimal training parameters
- Longer context windows
- Instruction-formatted data

Usage:
    python3 train_advanced_nsx_model.py
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import torch
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
DATA_FILE = "vmware-cloud-foundation-instruction.json"
OUTPUT_DIR = "./nsx_model_universal"
MAX_LENGTH = 512  # Longer context for better understanding

# System prompt added to all training samples
SYSTEM_PROMPT = """You are a VMware NSX and VCF technical expert with deep knowledge of network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology

"""

# ============================================================================
# TRAINING SCRIPT
# ============================================================================

def main():
    print("="*80)
    print("ADVANCED NSX FINE-TUNING FOR UNIVERSAL UNDERSTANDING")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Data: {DATA_FILE}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Max Length: {MAX_LENGTH}")
    print("="*80)
    
    # ========================================================================
    # 1. LOAD MODEL AND TOKENIZER
    # ========================================================================
    print("\n[1/6] Loading base model and tokenizer...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Detect device and set appropriate dtype
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        print("  Using CUDA GPU with float16")
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32  # MPS doesn't support float16/bfloat16 well
        print("  Using Apple MPS (Metal) with float32")
    else:
        device = "cpu"
        dtype = torch.float32
        print("  Using CPU with float32")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map=device,
        torch_dtype=dtype,
        trust_remote_code=True
    )
    
    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    
    print(f"✓ Model loaded: {MODEL_NAME}")
    print(f"✓ Device: {model.device}")
    
    # ========================================================================
    # 2. CONFIGURE LORA WITH ENHANCED CAPACITY
    # ========================================================================
    print("\n[2/6] Configuring LoRA for maximum generalization...")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        
        # Target more modules for better understanding
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # All attention
            "gate_proj", "up_proj", "down_proj"       # MLP layers
        ],
        
        # Increased capacity
        r=32,  # Higher rank = more capacity
        lora_alpha=64,  # 2x rank
        lora_dropout=0.1,
        
        # Train bias terms
        bias="all",
        
        inference_mode=False
    )
    
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ LoRA configured")
    print(f"  Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"  Total params: {total_params:,}")
    
    # ========================================================================
    # 3. LOAD AND PREPROCESS DATA
    # ========================================================================
    print(f"\n[3/6] Loading training data from {DATA_FILE}...")
    
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: {DATA_FILE} not found!")
        print("Please run: python3 augment_training_data.py")
        return
    
    raw_data = load_dataset("json", data_files=DATA_FILE)
    
    def preprocess(sample):
        """
        Add system prompt and format for instruction following
        """
        # Combine system prompt with question and answer
        text = SYSTEM_PROMPT + sample["prompt"] + " " + sample["completion"]
        
        tokenized = tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
        )
        
        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    print("  Tokenizing dataset...")
    data = raw_data.map(
        preprocess,
        remove_columns=raw_data["train"].column_names,
        desc="Tokenizing"
    )
    
    print(f"✓ Dataset prepared")
    print(f"  Training samples: {len(data['train']):,}")
    print(f"  Tokens per sample: {MAX_LENGTH}")
    
    # ========================================================================
    # 4. CONFIGURE TRAINING
    # ========================================================================
    print("\n[4/6] Configuring training parameters...")
    
    use_fp16 = device == "cuda"
    use_bf16 = False
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        
        # Training schedule
        num_train_epochs=12,
        learning_rate=3e-4,  # Optimal for LoRA
        
        # Batch configuration
        per_device_train_batch_size=2,  # Reduced due to longer sequences
        gradient_accumulation_steps=8,   # Effective batch size = 16
        
        # Optimization
        optim="adamw_torch",
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        # Learning rate schedule
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,  # 10% warmup
        
        # Regularization
        label_smoothing_factor=0.1,
        
        # Logging
        logging_steps=25,
        logging_first_step=True,
        
        # Saving
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        
        # Performance
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        
        # Misc
        report_to="none",
        disable_tqdm=False,
        load_best_model_at_end=False,
    )
    
    print("✓ Training configured")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"  Total steps: ~{len(data['train']) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")
    
    # ========================================================================
    # 5. TRAIN MODEL
    # ========================================================================
    print("\n[5/6] Starting training...")
    print("="*80)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        tokenizer=tokenizer,
    )
    
    # Train
    trainer.train()
    
    print("="*80)
    print("✓ Training complete!")
    
    # ========================================================================
    # 6. SAVE MODEL
    # ========================================================================
    print(f"\n[6/6] Saving model to {OUTPUT_DIR}...")
    
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("✓ Model saved successfully!")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("TRAINING COMPLETE - MODEL READY FOR UNIVERSAL QUESTIONS!")
    print("="*80)
    print(f"\nModel location: {OUTPUT_DIR}")
    print("\nThis model should now understand:")
    print("  ✓ Exact training questions")
    print("  ✓ Paraphrased variations")
    print("  ✓ New questions about trained concepts")
    print("  ✓ Questions combining multiple concepts")
    print("  ✓ Different phrasings and terminology")
    print("\nNext steps:")
    print("  1. Test with: python3 test_advanced_model.py")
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

