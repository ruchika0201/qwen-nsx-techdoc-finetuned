#!/usr/bin/env python3
"""
Interactive NSX Model Comparison Tool for Gemma

Ask questions in real-time and see responses from:
- 🔵 Original Gemma base model (before fine-tuning)
- 🟢 Fine-tuned Gemma model (after training)

Usage:
    python3 interactive_test_gemma.py
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch.tensor.*")

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
import torch
import sys

MODEL_PATH = "./nsx_model_gemma"
BASE_MODEL_NAME = "google/gemma-2-2b-it"

SYSTEM_PROMPT = """You are a VMware NSX and VCF technical expert with deep knowledge of network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology

"""

def print_header():
    print("\n" + "="*80)
    print("🔬 INTERACTIVE GEMMA NSX MODEL COMPARISON TOOL")
    print("="*80)
    print("\nCompare responses between:")
    print("  🔵 Original Gemma Model (before fine-tuning)")
    print("  🟢 Fine-Tuned Gemma Model (after training)")
    print("\nCommands:")
    print("  - Type your question and press Enter")
    print("  - Type 'quit' or 'exit' to stop")
    print("  - Type 'help' for example questions")
    print("  - Type 'clear' to clear screen")
    print("="*80 + "\n")


def print_help():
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
    Ask a Gemma model a question using proper chat template
    Gemma doesn't support system role, so we prepend it to the user message
    """
    user_message = SYSTEM_PROMPT.strip() + "\n\n" + question
    
    messages = [
        {"role": "user", "content": user_message}
    ]
    
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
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
    
    if prompt in response:
        answer = response[len(prompt):].strip()
    else:
        answer = response
    
    return answer


def clear_screen():
    import os
    os.system('clear' if os.name != 'nt' else 'cls')


def main():
    print_header()
    
    print("⏳ Loading Gemma models (this may take a minute)...\n")
    
    print("[1/2] Loading ORIGINAL Gemma base model...")
    try:
        base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
        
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
            low_cpu_mem_usage=True
        )
        base_model = base_model.to(device)
        
        if base_tokenizer.pad_token is None:
            base_tokenizer.pad_token = base_tokenizer.eos_token
        
        print("  ✓ Original Gemma model loaded!")
        
    except Exception as e:
        print(f"  ✗ ERROR loading base model: {e}")
        return
    
    print("\n[2/2] Loading FINE-TUNED Gemma model...")
    try:
        config = PeftConfig.from_pretrained(MODEL_PATH)
        
        finetuned_base = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        finetuned_base = finetuned_base.to(device)
        
        finetuned_model = PeftModel.from_pretrained(
            finetuned_base, 
            MODEL_PATH,
            is_trainable=False,
            adapter_name="default"
        )
        
        finetuned_model = finetuned_model.merge_and_unload()
        
        finetuned_tokenizer = AutoTokenizer.from_pretrained(
            config.base_model_name_or_path
        )
        
        if finetuned_tokenizer.pad_token is None:
            finetuned_tokenizer.pad_token = finetuned_tokenizer.eos_token
        
        print("  ✓ Fine-tuned Gemma model loaded!")
        
    except Exception as e:
        print(f"  ✗ ERROR loading fine-tuned model: {e}")
        print(f"\nMake sure you've trained the model first:")
        print(f"  python3 train_gemma_nsx_model.py")
        return
    
    print("\n" + "="*80)
    print("✅ MODELS READY! You can now ask questions.")
    print("="*80 + "\n")
    
    question_count = 0
    
    while True:
        try:
            question = input("❓ Your question: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using the Gemma NSX Model Comparison Tool!")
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
            
            print("\n" + "="*80)
            print(f"Question #{question_count}: {question}")
            print("="*80)
            
            print("\n🔵 ORIGINAL GEMMA MODEL (Before Fine-Tuning):")
            print("-" * 80)
            try:
                base_answer = ask_model(base_model, base_tokenizer, question)
                print(base_answer)
            except Exception as e:
                print(f"ERROR: {e}")
                base_answer = None
            
            print("\n🟢 FINE-TUNED GEMMA MODEL (After Training):")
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


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

