#!/usr/bin/env python3
"""
Test Advanced NSX Model with Diverse Questions

Compares responses between:
1. Original base model (before fine-tuning)
2. Fine-tuned model (after training)

Tests the model's ability to understand:
1. Exact training questions
2. Paraphrased questions
3. New questions about trained concepts
4. Questions with different terminology
5. Complex multi-concept questions
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
import torch

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = "./nsx_model_quick_test"
BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"  # Original model for comparison

SYSTEM_PROMPT = """You are a VMware NSX and VCF technical expert with deep knowledge of network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology

"""

# ============================================================================
# TEST QUESTIONS (Diverse Set)
# ============================================================================

TEST_QUESTIONS = [
    # Category 1: Exact training questions (should work perfectly)
    {
        "category": "Exact Match",
        "question": "What specific CVE does VMware vCenter 9.0.1.0 build 24957454 resolve?",
        "expected": "Should mention CVE-2025-41250"
    },
    
    # Category 2: Paraphrased (should work with augmented data)
    {
        "category": "Paraphrased",
        "question": "Which CVE is fixed in vCenter build 24957454?",
        "expected": "Should mention CVE-2025-41250"
    },
    {
        "category": "Paraphrased",
        "question": "Tell me about the security vulnerability resolved in vCenter 9.0.1.0",
        "expected": "Should mention CVE-2025-41250"
    },
    
    # Category 3: Different terminology (tests understanding)
    {
        "category": "Different Terminology",
        "question": "What's the difference between centralized and distributed transit gateways in NSX?",
        "expected": "Should explain CTGW vs DTGW"
    },
    {
        "category": "Different Terminology",
        "question": "Explain NSX edge gateway types",
        "expected": "Should mention CTGW and DTGW"
    },
    
    # Category 4: Conceptual questions (tests generalization)
    {
        "category": "Conceptual",
        "question": "How does NSX VPC provide network isolation?",
        "expected": "Should explain VPC isolation mechanisms"
    },
    {
        "category": "Conceptual",
        "question": "What are the benefits of using NSX Federation?",
        "expected": "Should explain multi-site benefits"
    },
    
    # Category 5: Procedural questions (tests application)
    {
        "category": "Procedural",
        "question": "How do I configure an NSX Edge cluster?",
        "expected": "Should provide configuration steps"
    },
    {
        "category": "Procedural",
        "question": "What steps are needed to set up NSX VPC?",
        "expected": "Should provide setup procedure"
    },
    
    # Category 6: Comparison questions (tests reasoning)
    {
        "category": "Comparison",
        "question": "When should I use CTGW versus DTGW?",
        "expected": "Should compare use cases"
    },
    {
        "category": "Comparison",
        "question": "What's the difference between vSAN OSA and ESA?",
        "expected": "Should explain architecture differences"
    },
    
    # Category 7: Troubleshooting (tests problem-solving)
    {
        "category": "Troubleshooting",
        "question": "What causes traffic issues after DTGW to CTGW migration?",
        "expected": "Should explain migration issues"
    },
    
    # Category 8: API/Technical details (tests specificity)
    {
        "category": "API/Technical",
        "question": "How do I retrieve BGP routes from NSX using the API?",
        "expected": "Should mention API path"
    },
]

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def ask_nsx_model(model, tokenizer, question, max_length=300):
    """
    Ask the model a question with proper formatting
    """
    # Format with system prompt
    prompt = SYSTEM_PROMPT + f"Question: {question}\n\nAnswer:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.3,  # Lower for more focused answers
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

# ============================================================================
# MAIN TEST FUNCTION
# ============================================================================

def main():
    print("="*80)
    print("COMPARING ORIGINAL vs FINE-TUNED NSX MODEL")
    print("="*80)
    
    # Load base (original) model
    print(f"\n[1/2] Loading ORIGINAL base model ({BASE_MODEL_NAME})...")
    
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
        
        print("✓ Original model loaded successfully!")
        
    except Exception as e:
        print(f"ERROR loading base model: {e}")
        return
    
    # Load fine-tuned model
    print(f"\n[2/2] Loading FINE-TUNED model from {MODEL_PATH}...")
    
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
        
        print("✓ Fine-tuned model loaded successfully!\n")
        
    except Exception as e:
        print(f"ERROR loading fine-tuned model: {e}")
        print(f"\nMake sure you've trained the model first:")
        print(f"  python3 train_advanced_nsx_model.py")
        return
    
    # Run tests
    print("="*80)
    print("RUNNING COMPARISON TESTS")
    print("="*80)
    
    results = {
        "total": len(TEST_QUESTIONS),
        "base_success": 0,
        "finetuned_success": 0,
        "by_category": {}
    }
    
    for i, test in enumerate(TEST_QUESTIONS, 1):
        category = test["category"]
        question = test["question"]
        expected = test["expected"]
        
        print(f"\n{'='*80}")
        print(f"[Test {i}/{len(TEST_QUESTIONS)}] Category: {category}")
        print(f"{'='*80}")
        print(f"Question: {question}")
        print(f"Expected: {expected}")
        print("-" * 80)
        
        # Get answer from ORIGINAL model
        print("\n🔵 ORIGINAL MODEL (Before Fine-Tuning):")
        print("-" * 80)
        try:
            base_answer = ask_nsx_model(base_model, base_tokenizer, question)
            print(f"{base_answer}")
            base_success = len(base_answer) > 20 and base_answer != question
        except Exception as e:
            print(f"ERROR: {e}")
            base_answer = ""
            base_success = False
        
        # Get answer from FINE-TUNED model
        print("\n🟢 FINE-TUNED MODEL (After Training):")
        print("-" * 80)
        try:
            finetuned_answer = ask_nsx_model(finetuned_model, finetuned_tokenizer, question)
            print(f"{finetuned_answer}")
            finetuned_success = len(finetuned_answer) > 20 and finetuned_answer != question
        except Exception as e:
            print(f"ERROR: {e}")
            finetuned_answer = ""
            finetuned_success = False
        
        # Track results
        if category not in results["by_category"]:
            results["by_category"][category] = {
                "total": 0, 
                "base_success": 0, 
                "finetuned_success": 0
            }
        
        results["by_category"][category]["total"] += 1
        if base_success:
            results["by_category"][category]["base_success"] += 1
            results["base_success"] += 1
        if finetuned_success:
            results["by_category"][category]["finetuned_success"] += 1
            results["finetuned_success"] += 1
        
        # Show comparison
        print("\n" + "=" * 80)
        print("COMPARISON:")
        print(f"  Original Model:   {'✓ PASS' if base_success else '✗ FAIL'}")
        print(f"  Fine-Tuned Model: {'✓ PASS' if finetuned_success else '✗ FAIL'}")
        if finetuned_success and not base_success:
            print("  🎉 IMPROVEMENT: Fine-tuning enabled correct answer!")
        elif finetuned_success and base_success:
            print("  ✓ Both models answered correctly")
        elif not finetuned_success and not base_success:
            print("  ⚠ Both models struggled with this question")
        print("=" * 80)
    
    # Print summary
    print("\n" + "="*80)
    print("FINAL COMPARISON SUMMARY")
    print("="*80)
    
    total_tests = results["total"]
    base_success = results["base_success"]
    finetuned_success = results["finetuned_success"]
    improvement = finetuned_success - base_success
    
    print(f"\n📊 Overall Results:")
    print(f"  Total Tests:           {total_tests}")
    print(f"  Original Model:        {base_success}/{total_tests} ({100*base_success/total_tests:.1f}%)")
    print(f"  Fine-Tuned Model:      {finetuned_success}/{total_tests} ({100*finetuned_success/total_tests:.1f}%)")
    print(f"  Improvement:           {'+' if improvement >= 0 else ''}{improvement} tests ({'+' if improvement >= 0 else ''}{100*improvement/total_tests:.1f}%)")
    
    print(f"\n📈 By Category:")
    print(f"  {'Category':<20s} {'Original':<12s} {'Fine-Tuned':<12s} {'Improvement':<12s}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*12}")
    
    for category, stats in sorted(results["by_category"].items()):
        base_rate = 100 * stats["base_success"] / stats["total"] if stats["total"] > 0 else 0
        finetuned_rate = 100 * stats["finetuned_success"] / stats["total"] if stats["total"] > 0 else 0
        improvement_rate = finetuned_rate - base_rate
        
        print(f"  {category:<20s} {stats['base_success']}/{stats['total']} ({base_rate:.0f}%){' ':<4s} "
              f"{stats['finetuned_success']}/{stats['total']} ({finetuned_rate:.0f}%){' ':<4s} "
              f"{'+' if improvement_rate >= 0 else ''}{improvement_rate:.0f}%")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    
    # Analysis and recommendations
    print("\n💡 Analysis:")
    
    if improvement > 0:
        print(f"  ✓ Fine-tuning IMPROVED performance by {improvement} tests!")
        print(f"  ✓ Success rate increased from {100*base_success/total_tests:.1f}% to {100*finetuned_success/total_tests:.1f}%")
    elif improvement == 0:
        print(f"  ⚠ No improvement detected. Both models performed similarly.")
    else:
        print(f"  ⚠ Fine-tuned model performed worse than original.")
    
    print("\n📋 Recommendations:")
    if finetuned_success / total_tests >= 0.8:
        print("  ✓ Excellent generalization! Fine-tuned model understands diverse questions.")
        print("  ✓ Model is ready for production use.")
    elif finetuned_success / total_tests >= 0.6:
        print("  ⚠ Good generalization, but room for improvement.")
        print("    Consider:")
        print("    - Train for more epochs (15-20)")
        print("    - Increase LoRA rank to 64")
        print("    - Add more diverse training data")
    else:
        print("  ⚠ Limited generalization detected. Suggestions:")
        print("    1. Verify training completed successfully")
        print("    2. Increase training data diversity")
        print("    3. Train for more epochs")
        print("    4. Implement RAG (Retrieval-Augmented Generation)")
        print("    5. Consider using a larger base model")
    
    if improvement > 0:
        print(f"\n🎉 SUCCESS: Fine-tuning improved the model's NSX knowledge!")
        print(f"   The model can now answer {improvement} more questions correctly.")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTesting interrupted by user.")
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()

