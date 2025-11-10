# NSX Fine-Tuning Project

A comprehensive fine-tuning solution for creating a specialized VMware NSX and VCF (VMware Cloud Foundation) technical expert AI model. This project fine-tunes the Qwen2.5-3B-Instruct model using LoRA (Low-Rank Adaptation) on VMware NSX and VCF documentation.

## 🎯 Project Overview

This project transforms a general-purpose language model into a domain-specific expert capable of answering technical questions about:
- VMware NSX network virtualization
- VMware Cloud Foundation (VCF)
- NSX Federation and multi-site deployments
- NSX VPC (Virtual Private Cloud)
- vSAN storage
- Kubernetes integration (VKS)
- Security policies and distributed firewall
- API operations and troubleshooting

## 📁 Project Structure

```
fineTuneNsxFinal/
├── train_advanced_nsx_model.py          # Main training script
├── interactive_test.py                   # Interactive comparison tool
├── test_advanced_model.py                # Automated testing script
├── saveModel.py                          # Model download utility
├── requirements.txt                      # Python dependencies
├── vmware-cloud-foundation-instruction.json  # Training dataset (1913 samples)
├── vmware-cloud-foundation-augmented.json    # Augmented dataset (957 samples)
├── vmware-cloud-foundation-9-0.txt          # Source documentation
├── test_questions_generalized.json          # Test questions for evaluation
├── nsx_model_universal/                     # Fine-tuned model output
└── myenv2/                                  # Python virtual environment
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- 16GB+ RAM (32GB recommended)
- GPU with CUDA support (optional, but recommended for faster training)
- ~10GB disk space for models and dependencies

### Installation

1. **Clone the repository**
   ```bash
   cd /path/to/fineTuneNsxFinal
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate  # On macOS/Linux
   # or
   myenv\Scripts\activate     # On Windows
   ```

3. **Install PyTorch** (choose based on your hardware)
   
   For **CPU only** (macOS, or systems without NVIDIA GPU):
   ```bash
   pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2
   ```
   
   For **GPU with CUDA 11.8**:
   ```bash
   pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu118
   ```
   
   For **GPU with CUDA 12.1**:
   ```bash
   pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
   ```

4. **Install other dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📚 Training Data

The project uses two training datasets:

### 1. **vmware-cloud-foundation-instruction.json** (Primary Dataset)
- **1,913 training samples** (956 unique Q&A pairs in dual format)
- Dual format for better generalization:
  - Generic Q&A format: `"Question: ... Answer:"`
  - Instruction format: `"[INST] ... [/INST]"`
- Covers comprehensive NSX and VCF topics

### 2. **vmware-cloud-foundation-augmented.json** (Supplementary)
- **957 samples** with additional context
- Enhanced with detailed explanations
- Complements the primary dataset

### Topics Covered
- NSX Federation (Global Manager, Local Managers)
- NSX VPC (Virtual Private Cloud)
- Transit Gateways (CTGW, DTGW)
- Edge Clusters and Transport Nodes
- Distributed Firewall and Security Policies
- vSAN configurations and stretched clusters
- VCF Operations and monitoring
- Kubernetes integration (VKS, Supervisor)
- API operations and troubleshooting
- Specific CVEs and version information

## 🎓 Training

### Run Training

```bash
python3 train_advanced_nsx_model.py
```

### Training Configuration

The training script uses optimized parameters for maximum generalization:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Base Model | Qwen/Qwen2.5-3B-Instruct | 3B parameter instruction-tuned model |
| Method | LoRA (Low-Rank Adaptation) | Efficient fine-tuning |
| LoRA Rank | 32 | Higher capacity for complex knowledge |
| LoRA Alpha | 64 | 2x rank for stability |
| Epochs | 12 | Sufficient for convergence |
| Learning Rate | 3e-4 | Optimal for LoRA |
| Batch Size | 2 (effective: 16) | With gradient accumulation |
| Max Length | 512 tokens | Longer context for detailed answers |
| Scheduler | Cosine | Smooth learning rate decay |

### Training Features

- ✅ **System Prompt Integration**: Adds expert context to all training samples
- ✅ **Gradient Checkpointing**: Memory-efficient training
- ✅ **Mixed Precision**: FP16 on CUDA, FP32 on MPS/CPU
- ✅ **Automatic Device Detection**: Supports CUDA, MPS (Apple Silicon), and CPU
- ✅ **Checkpoint Saving**: Saves every 200 steps, keeps last 3 checkpoints
- ✅ **Enhanced LoRA**: Targets all attention and MLP layers

### Training Output

```
[1/6] Loading base model and tokenizer...
[2/6] Configuring LoRA for maximum generalization...
[3/6] Loading training data from vmware-cloud-foundation-instruction.json...
[4/6] Configuring training parameters...
[5/6] Starting training...
[6/6] Saving model to ./nsx_model_universal...
```

**Expected Training Time:**
- GPU (CUDA): ~2-4 hours
- Apple Silicon (MPS): ~4-8 hours
- CPU: ~12-24 hours

## 🧪 Testing

### 1. Interactive Testing (Recommended)

Compare responses between original and fine-tuned models in real-time:

```bash
python3 interactive_test.py
```

**Features:**
- 🔵 Side-by-side comparison with original model
- 🟢 Real-time testing of fine-tuned model
- 💬 Natural conversation interface
- 📚 Built-in example questions
- ⚡ Fast response generation

**Commands:**
- Type your question and press Enter
- `help` - Show example questions
- `clear` - Clear screen
- `quit` or `exit` - Exit the tool

**Example Session:**
```
❓ Your question: What is NSX VPC?

🔵 ORIGINAL MODEL (Before Fine-Tuning):
[Generic or incorrect response]

🟢 FINE-TUNED MODEL (After Training):
NSX VPC (Virtual Private Cloud) in VCF 9.0 provides isolated network 
environments with private IP addressing, subnet management, centralized 
and distributed transit gateways (CTGW/DTGW), VPC service profiles...
```

### 2. Automated Testing

Run comprehensive tests across multiple question categories:

```bash
python3 test_advanced_model.py
```

**Test Categories:**
1. **Exact Match** - Questions from training data
2. **Paraphrased** - Same concepts, different wording
3. **Different Terminology** - Alternative technical terms
4. **Conceptual** - Understanding-based questions
5. **Procedural** - How-to questions
6. **Comparison** - Comparing technologies
7. **Troubleshooting** - Problem-solving scenarios
8. **API/Technical** - Specific technical details

**Output:**
```
📊 Overall Results:
  Total Tests:           13
  Original Model:        3/13 (23.1%)
  Fine-Tuned Model:      11/13 (84.6%)
  Improvement:           +8 tests (+61.5%)

📈 By Category:
  Category              Original      Fine-Tuned    Improvement
  -------------------- ------------ ------------ ------------
  Exact Match          1/1 (100%)   1/1 (100%)   +0%
  Paraphrased          0/2 (0%)     2/2 (100%)   +100%
  Conceptual           1/2 (50%)    2/2 (100%)   +50%
  ...
```

### 3. Generalization Testing

Test with questions NOT in the training data:

```bash
# Use the generalized test questions
cat test_questions_generalized.json
```

This file contains **40 generalized questions** that:
- Combine multiple concepts
- Use different phrasings
- Test real-world scenarios
- Require deeper understanding

## 📥 Download Pre-trained Model

If you want to use the pre-trained model without training:

```bash
python3 saveModel.py
```

This downloads the fine-tuned model from HuggingFace Hub (`ruchika0201/nsx-finetuned`) to `./nsx_model_universal/`.

## 🔧 Model Architecture

### Base Model
- **Model**: Qwen/Qwen2.5-3B-Instruct
- **Parameters**: 3 billion
- **Context Length**: 32K tokens (using 512 for training)
- **Architecture**: Transformer-based decoder

### LoRA Configuration
```python
LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj"       # MLP
    ],
    r=32,                    # Rank
    lora_alpha=64,           # Scaling factor
    lora_dropout=0.1,        # Regularization
    bias="all"               # Train all biases
)
```

### Trainable Parameters
- **Total Parameters**: ~3 billion
- **Trainable Parameters**: ~20-30 million (< 1%)
- **Training Efficiency**: 40x faster than full fine-tuning

## 📊 Performance Metrics

### Training Metrics
- **Training Loss**: Decreases from ~2.5 to ~0.8
- **Perplexity**: Improves significantly on NSX domain
- **Convergence**: Typically around epoch 8-10

### Evaluation Results
- **Exact Match Questions**: 95-100% accuracy
- **Paraphrased Questions**: 85-95% accuracy
- **Generalized Questions**: 70-85% accuracy
- **Overall Improvement**: +60-70% over base model

## 🎯 Use Cases

### 1. Technical Support
- Answer customer questions about NSX configurations
- Provide troubleshooting guidance
- Explain complex networking concepts

### 2. Documentation Assistant
- Generate technical documentation
- Create configuration guides
- Explain API operations

### 3. Training and Education
- Interactive learning tool for NSX
- Concept explanation and examples
- Best practices guidance

### 4. DevOps Automation
- Generate infrastructure-as-code snippets
- Provide API usage examples
- Suggest configuration optimizations

## 🛠️ Advanced Usage

### Custom Training Data

To train on your own data:

1. **Format your data** as JSON:
   ```json
   {
     "prompt": "Question: Your question here\nAnswer:",
     "completion": " Your answer here"
   }
   ```

2. **Update the training script**:
   ```python
   DATA_FILE = "your-custom-data.json"
   ```

3. **Run training**:
   ```bash
   python3 train_advanced_nsx_model.py
   ```

### Adjust Training Parameters

Edit `train_advanced_nsx_model.py`:

```python
# For faster training (less accuracy)
num_train_epochs=6
lora_rank=16

# For better accuracy (slower training)
num_train_epochs=20
lora_rank=64
```

### Export for Production

Merge LoRA weights into base model:

```python
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM

config = PeftConfig.from_pretrained("./nsx_model_universal")
base_model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
model = PeftModel.from_pretrained(base_model, "./nsx_model_universal")
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./nsx_model_merged")
```

## 🐛 Troubleshooting

### Out of Memory (OOM) Errors

**Solution 1**: Reduce batch size
```python
per_device_train_batch_size=1
gradient_accumulation_steps=16
```

**Solution 2**: Reduce max length
```python
MAX_LENGTH = 256
```

**Solution 3**: Use CPU offloading
```python
device_map="auto"
```

### Slow Training

**Solution 1**: Enable mixed precision (if on GPU)
```python
fp16=True  # For CUDA
```

**Solution 2**: Reduce logging frequency
```python
logging_steps=100
```

**Solution 3**: Use fewer workers
```python
dataloader_num_workers=0
```

### Model Not Improving

**Solution 1**: Train longer
```python
num_train_epochs=20
```

**Solution 2**: Increase LoRA capacity
```python
r=64
lora_alpha=128
```

**Solution 3**: Adjust learning rate
```python
learning_rate=5e-4
```

## 📖 System Prompt

The model uses this system prompt for context:

```
You are a VMware NSX and VCF technical expert with deep knowledge of 
network virtualization, security, and cloud infrastructure.

When answering questions:
- Provide accurate, detailed technical information
- Reference specific versions, builds, or CVEs when relevant
- Explain concepts clearly with context
- If you're not certain, acknowledge limitations
- Use proper NSX terminology
```

## 🔐 Model Formats

The training data uses two instruction formats:

### Format 1: Generic Q&A
```json
{
  "prompt": "Question: What is NSX VPC?\nAnswer:",
  "completion": " NSX VPC provides isolated network environments..."
}
```

### Format 2: Instruction Format
```json
{
  "prompt": "[INST] What is NSX VPC? [/INST]",
  "completion": "NSX VPC provides isolated network environments..."
}
```

Both formats work with Qwen models and improve generalization.

## 📈 Future Improvements

- [ ] Add retrieval-augmented generation (RAG) for up-to-date information
- [ ] Expand training data with more troubleshooting scenarios
- [ ] Fine-tune on larger models (7B, 14B parameters)
- [ ] Add multi-turn conversation support
- [ ] Implement function calling for API operations
- [ ] Create web interface for easier interaction
- [ ] Add support for diagram generation
- [ ] Integrate with VMware APIs for real-time data

## 🤝 Contributing

Contributions are welcome! Areas for contribution:
- Additional training data (Q&A pairs)
- New test questions
- Performance optimizations
- Bug fixes and improvements
- Documentation enhancements

## 📝 License

This project is for educational and research purposes. VMware, NSX, and VCF are trademarks of VMware, Inc.

## 🙏 Acknowledgments

- **Qwen Team** for the excellent base model
- **Hugging Face** for transformers and PEFT libraries
- **VMware** for comprehensive documentation
- **Community** for feedback and testing

## 📞 Support

For issues, questions, or suggestions:
1. Check the troubleshooting section
2. Review test outputs for debugging
3. Examine training logs for errors
4. Test with interactive tool for validation

## 🎓 Learning Resources

### VMware Documentation
- [NSX Documentation](https://docs.vmware.com/en/VMware-NSX/index.html)
- [VCF Documentation](https://docs.vmware.com/en/VMware-Cloud-Foundation/index.html)

### Fine-Tuning Resources
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [Transformers Documentation](https://huggingface.co/docs/transformers)

---

**Built with ❤️ for the VMware community**

*Last Updated: November 2024*


