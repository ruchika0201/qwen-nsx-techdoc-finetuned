#!/usr/bin/env python3
"""
Interactive NSX Model Comparison Tool

Ask questions in real-time and see responses from:
- 🔵 Original base model (before fine-tuning)
- 🟢 Fine-tuned model (after training)

Usage:
    python3 interactive_test.py
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch.tensor.*")

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
import torch
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = "./nsx_model_universal"
BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

SYSTEM_PROMPT = """You are a VMware NSX and VCF technical expert with deep knowledge of network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology

"""

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def print_header():
    """Print welcome header"""
    print("\n" + "="*80)
    print("🔬 INTERACTIVE NSX MODEL COMPARISON TOOL")
    print("="*80)
    print("\nCompare responses between:")
    print("  🔵 Original Model (before fine-tuning)")
    print("  🟢 Fine-Tuned Model (after training)")
    print("\nCommands:")
    print("  - Type your question and press Enter")
    print("  - Type 'quit' or 'exit' to stop")
    print("  - Type 'help' for example questions")
    print("  - Type 'clear' to clear screen")
    print("="*80 + "\n")


def print_help():
    """Print example questions"""
    print("\n" + "="*80)
    print("📚 EXAMPLE QUESTIONS")
    print("="*80)
    print("\n1. Exact Technical Questions:")
    print("   - What specific CVE does VMware vCenter 9.0.1.0 build 24957454 resolve?")
    print("   - What is the NSX API path for retrieving BGP routes?")
    print("\n2. Conceptual Questions:")
    print("   - What is NSX VPC?")
    print("   - How does NSX Federation work?")
    print("   - Explain NSX Edge clusters")
    print("\n3. Comparison Questions:")
    print("   - What's the difference between CTGW and DTGW?")
    print("   - Compare vSAN OSA and ESA")
    print("\n4. Procedural Questions:")
    print("   - How do I configure an NSX Edge cluster?")
    print("   - What steps are needed to set up NSX VPC?")
    print("\n5. Troubleshooting Questions:")
    print("   - What causes traffic issues after DTGW to CTGW migration?")
    print("   - How do I troubleshoot NSX connectivity issues?")
    print("="*80 + "\n")


def ask_model(model, tokenizer, question, max_length=300):
    """
    Ask a model a question and get the response
    """
    # Format with system prompt
    prompt = SYSTEM_PROMPT + f"Question: {question}\n\nAnswer:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.3,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id
    )
    
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Extract answer (remove prompt)
    if "Answer:" in response:
        answer = response.split("Answer:")[-1].strip()
    else:
        answer = response
    
    return answer


def clear_screen():
    """Clear the terminal screen"""
    import os
    os.system('clear' if os.name != 'nt' else 'cls')


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    print_header()
    
    # ========================================================================
    # LOAD MODELS
    # ========================================================================
    
    print("⏳ Loading models (this may take a minute)...\n")
    
    # Load original model
    print("[1/2] Loading ORIGINAL base model...")
    try:
        base_tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_NAME,
            trust_remote_code=True
        )
        # Detect device and set appropriate dtype
        if torch.cuda.is_available():
            dtype = torch.float16
            device = "cuda"
        elif torch.backends.mps.is_available():
            dtype = torch.float32
            device = "mps"
        else:
            dtype = torch.float32
            device = "cpu"
        
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        base_model = base_model.to(device)
        
        if base_tokenizer.pad_token is None:
            base_tokenizer.pad_token = base_tokenizer.eos_token
        
        print("  ✓ Original model loaded!")
        
    except Exception as e:
        print(f"  ✗ ERROR loading base model: {e}")
        return
    
    # Load fine-tuned model
    print("\n[2/2] Loading FINE-TUNED model...")
    try:
        config = PeftConfig.from_pretrained(MODEL_PATH)
        # Use same dtype as base model
        finetuned_base = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        finetuned_base = finetuned_base.to(device)
        
        finetuned_model = PeftModel.from_pretrained(
            finetuned_base, 
            MODEL_PATH,
            is_trainable=False,
            adapter_name="default"
        )
        
        # Merge and unload for easier inference
        finetuned_model = finetuned_model.merge_and_unload()
        
        finetuned_tokenizer = AutoTokenizer.from_pretrained(
            config.base_model_name_or_path,  # Load from base model
            trust_remote_code=True
        )
        
        if finetuned_tokenizer.pad_token is None:
            finetuned_tokenizer.pad_token = finetuned_tokenizer.eos_token
        
        print("  ✓ Fine-tuned model loaded!")
        
    except Exception as e:
        print(f"  ✗ ERROR loading fine-tuned model: {e}")
        print(f"\nMake sure you've trained the model first:")
        print(f"  python3 train_quick_test.py")
        return
    
    print("\n" + "="*80)
    print("✅ MODELS READY! You can now ask questions.")
    print("="*80 + "\n")
    
    # ========================================================================
    # INTERACTIVE LOOP
    # ========================================================================
    
    question_count = 0
    
    while True:
        try:
            # Get user input
            question = input("❓ Your question: ").strip()
            
            # Handle commands
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using the NSX Model Comparison Tool!")
                print(f"   Total questions asked: {question_count}")
                print("="*80 + "\n")
                break
            
            if question.lower() == 'help':
                print_help()
                continue
            
            if question.lower() == 'clear':
                clear_screen()
                print_header()
                continue
            
            question_count += 1
            
            # Show question
            print("\n" + "="*80)
            print(f"Question #{question_count}: {question}")
            print("="*80)
            
            # Get response from original model
            print("\n🔵 ORIGINAL MODEL (Before Fine-Tuning):")
            print("-" * 80)
            try:
                base_answer = ask_model(base_model, base_tokenizer, question)
                print(base_answer)
            except Exception as e:
                print(f"ERROR: {e}")
                base_answer = None
            
            # Get response from fine-tuned model
            print("\n🟢 FINE-TUNED MODEL (After Training):")
            print("-" * 80)
            try:
                finetuned_answer = ask_model(
                    finetuned_model, 
                    finetuned_tokenizer, 
                    question
                )
                print(finetuned_answer)
            except Exception as e:
                print(f"ERROR: {e}")
                finetuned_answer = None
            
            # Quick comparison
            print("\n" + "="*80)
            if base_answer and finetuned_answer:
                if len(finetuned_answer) > len(base_answer) * 0.8:
                    print("💡 Both models provided answers. Compare them above!")
                else:
                    print("💡 Fine-tuned model provided a more concise answer.")
            print("="*80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            print(f"   Total questions asked: {question_count}")
            print("="*80 + "\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            continue


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

