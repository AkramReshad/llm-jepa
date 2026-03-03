## Comprehensive Codebase Exploration Report: LLM-JEPA

### 1. Project Overview

**LLM-JEPA** is a framework for fine-tuning large language models using a novel **Joint Embedding Predictive Architecture (JEPA)** approach. The project focuses on semantic tube prediction and representation learning for instruction-tuned models.

**Key Concepts:**
- **JEPA Loss**: A representation regularization technique that makes the model's embeddings of semantically related text and code similar
- **Text/Code Prediction**: Treats user queries as "Text" and assistant responses as "Code"
- **Additive Mask**: Optimization to combine multiple forward passes into one using attention masking
- **Random JEPA-Loss Dropout**: Probabilistically skips JEPA loss computation to reduce compute cost while maintaining performance

---

### 2. Directory Structure

```
/home/user/llm-jepa/
├── README.md                    # Documentation
├── LICENSE                      # License file
├── setup.sh                     # Environment setup instructions
├── run.sh                       # Training driver script for standard models
├── run8bh200.sh                 # Training driver for 8B models on H200 GPUs
├── run_stp.sh                   # Semantic Tube Prediction driver
├── finetune.py                  # Main training script (1073 lines)
├── finetune8bh200.py            # Training script for large models (943 lines)
├── stp.py                       # Semantic Tube Prediction training (1667 lines)
├── evaluate.py                  # Evaluation and inference script (868 lines)
├── datasets/                    # Pre-processed dataset files
│   ├── gsm8k_train.jsonl        # Math problem solving (5.1MB)
│   ├── gsm8k_test.jsonl         # (917KB)
│   ├── synth_train.jsonl        # Synthetic regex task (2.1MB)
│   ├── synth_test.jsonl         # (521KB)
│   ├── turk_train.jsonl         # Turkic language tasks (2.0MB)
│   ├── turk_test.jsonl          # (509KB)
│   ├── spider_train.jsonl       # SQL generation (2.4MB)
│   ├── spider_test.jsonl        # (527KB)
│   ├── paraphrase_train.jsonl   # Paraphrasing (81MB, pretrain only)
│   ├── rotten_tomatoes_train.jsonl  # Sentiment (2.5MB)
│   ├── rotten_tomatoes_test.jsonl   # (312KB)
│   ├── yelp_train.jsonl         # Review classification (7.3MB)
│   ├── yelp_test.jsonl          # (1.8MB)
│   ├── nq_open_train.jsonl      # Open-domain QA (1.7MB)
│   ├── nq_open_test.jsonl       # (389KB)
│   ├── hellaswag_train.jsonl    # Common sense reasoning (11.8MB)
│   ├── hellaswag_test.jsonl     # (2.9MB)
│   └── spider_data.zip          # SQLite databases for spider evaluation
└── .git/                        # Git repository
```

---

### 3. Main Entry Points & Training Scripts

#### **A. Primary Training Script: `/home/user/llm-jepa/finetune.py`**

**Purpose**: Main fine-tuning script supporting both standard and JEPA-enhanced training.

**Key Functions**:
1. **`load_and_prepare_dataset()`** (lines 61-293): Loads JSONL datasets and tokenizes conversations
   - Handles multiple message formats (OpenAI chat, plain text)
   - Separates training data into three components: full conversation, user input, assistant response
   - Creates proper label masking for language modeling
   - Supports Gemma-specific message formatting

2. **`setup_model_and_tokenizer()`** (lines 395-491): Model and tokenizer initialization
   - Loads pre-trained models from HuggingFace
   - Handles special tokens for different model families
   - Adds custom tokens: `<|predictor_1|>` through `<|predictor_10|>`, `<|eot_id|>`, `<|perception|>`
   - Optional LoRA configuration with rank customization
   - Supports random initialization for pretraining

3. **`RepresentationTrainer`** class (lines 494-725): Custom Trainer extending HuggingFace's Trainer
   - **`build_with_additive_mask()`**: Combines multiple forward passes using 4D additive attention mask
   - **`forward()`**: Executes main forward pass and optional JEPA forward passes
   - **`compute_loss()`**: Computes combined loss: `total_loss = gamma * lm_loss + lambda * jepa_loss`

4. **`ProfilerFLOPCallback`** (lines 728-753): FLOP tracking for compute efficiency analysis

**Command-line Arguments**:
- `--train_file`: Training data path
- `--lbd`: Lambda for JEPA loss (default 0.1)
- `--gamma`: Gamma for LLM loss (default 1.0)
- `--last_token`: Index of last token for similarity computation (model-dependent)
- `--predictors`: Number of predictor tokens (0-10)
- `--additive_mask`: Use 4D attention mask optimization
- `--jepa_l2`, `--jepa_mse`: Loss function ablations
- `--jepa_ratio`: Random JEPA loss dropout rate
- `--regular`: Use standard training (disable JEPA)

#### **B. Training Driver Scripts**

**`/home/user/llm-jepa/run.sh`**:
- Two main functions: `run_regular()` and `run_jepa()`
- Runs 8 GPUs via `torchrun --nproc_per_node=8`
- Fixed 4 epochs, 5 random seeds
- Tests with multiple values: `lbd=[0.5, 2.0]`, `predictors=[0, 1, 2]`
- Example models: Llama-3.2-1B, OpenELM, Gemma-2-2b, Phi-1.5, OLMo-2

**`/home/user/llm-jepa/run8bh200.sh`**:
- For training larger models (up to 8B) on H200 GPUs
- Similar structure but optimized for memory usage

---

### 4. Core Model Architecture & Loss Functions

#### **Data Processing Pipeline**

**Input Format** (JSONL): Each example contains `messages` array:
```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

**Processing Steps**:
1. Apply model-specific chat templates
2. Tokenize to max_length=512 with padding
3. Create label masks (only supervise assistant responses)
4. Extract three separate sequences:
   - **Full**: Complete conversation
   - **User (Text)**: Only user query with optional predictor tokens
   - **Assistant (Code)**: Only assistant response

#### **Training Objectives**

**Standard Fine-tuning**:
```
LM_Loss = Cross-entropy over assistant token predictions
```

**LLM-JEPA Fine-tuning**:
```
JEPA_Loss = 1.0 - mean(cosine_similarity(Enc(Text), Enc(Code)))
            OR
            MSE(user_embedding, assistant_embedding)
            OR
            InfoNCE loss (contrastive)

Total_Loss = gamma * LM_Loss + lambda * JEPA_Loss
```

**Key Implementation Details** (finetune.py lines 678-725):
```python
# Extract last token embeddings
user_embedding = user_hidden_states[batch_idx, last_token_user_idx, :]
assistant_embedding = assistant_hidden_states[batch_idx, last_token_assistant_idx, :]

# Compute cosine similarity
cosine_similarity = F.cosine_similarity(user_embedding, assistant_embedding)

# JEPA Loss (default)
jepa_loss = 1.0 - torch.mean(cosine_similarity)

# Total Loss
total_loss = gamma * lm_loss + lbd * jepa_loss
```

#### **Additive Mask Optimization** (lines 546-576)

Combines two forward passes (user + assistant) into one by using 4D attention mask:
- Concatenates user and assistant input_ids
- Creates block-diagonal attention mask with causal masking
- Extracts embeddings from appropriate positions post-forward pass
- Reduces compute from 3x to 2x compared to standard training

#### **Random JEPA-Loss Dropout** (lines 547-553)

When `jepa_ratio` set to `1 - alpha`:
- Probability `alpha`: Skip JEPA loss computation
- Probability `1 - alpha`: Include JEPA loss
- Average compute: `(2 - alpha)X` vs standard 1X
- Enables significant speedup with minimal performance loss

---

### 5. Data Processing Pipeline Details

#### **Tokenization Strategy** (finetune.py lines 71-218)

1. **Chat Template Application**: Uses tokenizer's chat template for format-specific handling
2. **Label Masking**: Creates `-100` masks for input tokens (ignored in loss)
3. **Multi-Sequence Creation**:
   - Full conversation: supervises only assistant response
   - User input: masks all tokens (`labels = [-100, ...]`)
   - Assistant output: masks all tokens (used for contrastive learning)

#### **Dataset Sources** (README lines 80-91)

1. **synth/turk**: Regex generation tasks (arxiv.org/abs/1608.03000)
2. **gsm8k**: Grade school math (arxiv.org/abs/2110.14168)
3. **spider**: SQL generation with database execution (arxiv.org/abs/1809.08887)
4. **paraphrase**: HuggingFace cestwc/paraphrase (pretraining only)
5. **rotten_tomatoes**: Cornell movie reviews (sentiment classification)
6. **yelp**: Yelp review classification
7. **nq_open**: Open-domain QA (arxiv.org/abs/1906.00300)
8. **hellaswag**: Common sense reasoning (HuggingFace)

---

### 6. Evaluation Pipeline (`/home/user/llm-jepa/evaluate.py`)

#### **Key Components**

1. **`load_model_and_tokenizer()`** (lines 159-222)
   - Loads fine-tuned or original models
   - Supports 4-bit/8-bit quantization
   - Handles special tokens and chat templates

2. **`generate_response()`** (lines 303-343)
   - Beam search (default greedy with `num_beams=1`)
   - Max 128 new tokens by default
   - Returns only generated portion

3. **`get_sequence_embedding()`** (lines 346-381)
   - Extracts hidden states from specified layer (default last)
   - Supports pooling: "last" (last token), "mean", "cls"

4. **`process_dataset()`** (lines 519-673)
   - Main evaluation loop
   - Computes success rates
   - Splits tuned/untuned samples (exact match vs failure)
   - Optional t-SNE visualization
   - Computes cosine similarity statistics

5. **Dataset-Specific Evaluation Functions**:
   - **GSM8K**: Extracts final answer after `#### ` pattern
   - **Spider**: Executes generated SQL and compares results with ground truth
   - **NQ-Open**: Checks if generated answer appears in ground truth list
   - **Others**: Exact string matching

#### **Metrics**:
```
Success Rate = (correct_predictions) / (total_predictions)
Similarity (tuned): Mean cosine_similarity for correct predictions
Similarity (untuned): Mean cosine_similarity for incorrect predictions
Quantiles: [0.1, 0.2, 0.5, 0.8, 0.9] for distribution analysis
```

---

### 7. Semantic Tube Prediction (`/home/user/llm-jepa/stp.py`)

**Purpose**: Alternative JEPA variant using "tube" prediction with masking and curvature-based losses.

**Key Features**:
- **`--linear=random_span`**: Semantic Tube Prediction variant
- **`--linear=e2e`**: Two-view ablation
- **`--linear=curvature`**: Curvature-based loss
- **`--random_span_mask`**: Apply random span masking to inputs
- **`--random_span_mask_recover`**: Masking recovery strategy

**Usage**: `run_stp.sh` - runs STP fine-tuning with multiple configurations

---

### 8. Key Abstractions & Component Integration

#### **Architecture Flow**

```
Input Data (JSONL)
    ↓
load_and_prepare_dataset()
    ├→ Apply chat template
    ├→ Create three sequences (full, user, assistant)
    ├→ Tokenize with proper label masking
    └→ Return DataCollator-compatible format
    ↓
RepresentationTrainer
    ├→ build_with_additive_mask() [optional]
    │  └→ Combine user+assistant in single forward pass
    ├→ forward() [standard or optimized]
    │  └→ Extract hidden states at last_token position
    └→ compute_loss()
       ├→ LM loss: cross-entropy on supervised tokens
       └→ JEPA loss: 1 - cosine_sim(user_embedding, code_embedding)
    ↓
Training Loop (HuggingFace Trainer)
    └→ Gradient accumulation, distributed training, checkpointing
    ↓
Fine-tuned Model
    ↓
evaluate.py
    ├→ Load model + tokenizer
    ├→ Generate responses
    ├→ Compute task-specific metrics (SQL, math, etc.)
    ├→ Calculate similarity statistics
    └→ Report success rates
```

#### **Key Configuration Parameters**

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `lbd` | 0.1 | JEPA loss weight |
| `gamma` | 1.0 | LLM loss weight |
| `last_token` | -2 | Embedding extraction position |
| `predictors` | 0 | Number of predictor tokens |
| `additive_mask` | False | Use 4D attention mask optimization |
| `jepa_ratio` | -1.0 | Random JEPA loss dropout rate |
| `num_epochs` | 4 | Fixed training epochs |
| `batch_size` | 4 | Per-device batch size |
| `learning_rate` | 1e-5 | Training learning rate |

---

### 9. Setup & Dependencies

**From `setup.sh`**:
- Core: `transformers`, `datasets`, `accelerate`, `peft`
- Optional: `matplotlib`, `scikit-learn`, `protobuf`, `sentencepiece`
- CUDA requirement: 126/128
- Torch version: 2.7.0-2.7.1
- Requires: `torchrun` for distributed training, `sqlite3` for spider evaluation

---

### 10. Key Files Summary

| File | Lines | Purpose |
|------|-------|---------|
| `finetune.py` | 1073 | Main training pipeline |
| `stp.py` | 1667 | Semantic Tube Prediction variant |
| `evaluate.py` | 868 | Evaluation & inference |
| `finetune8bh200.py` | 943 | Large model fine-tuning |
| `run.sh` | 96 | Training driver |
| `run_stp.sh` | 87 | STP driver |

---

### 11. Notable Technical Features

1. **Multi-GPU Training**: Uses `torchrun` with NCCL backend for distributed training
2. **LoRA Support**: Efficient fine-tuning with LoRA (rank 8-64, default 16)
3. **Gradient Checkpointing**: Memory optimization enabled
4. **BFloat16 Mixed Precision**: Default precision for modern GPUs
5. **Attention Mask Optimization**: 4D additive masks reduce forward passes
6. **FLOP Profiling**: Tracks compute efficiency across training steps
7. **Dataset-Specific Evaluation**: Different metrics for SQL, math, regex, QA tasks
8. **Checkpoint Management**: Saves best models during training
9. **Random Seed Control**: Reproducible experiments with fixed seeds
10. **Special Token Handling**: Custom predictor tokens for multi-task learning

---

### 12. Experimental Configuration

From `run.sh` (lines 63-95):
- **Models tested**: Llama-3.2-1B, OpenELM-1.1B, Gemma-2-2b, Phi-1.5, OLMo-2-1B
- **Datasets**: GSM8K, Spider, Synth, Turk, Rotten Tomatoes, Yelp
- **Lambda values**: [0.5, 2.0] (JEPA loss weights)
- **Predictor counts**: [0, 1, 2]
- **Seeds**: 5 random seeds for statistical significance
- **Learning rate**: 1e-5 (fixed)
- **Epochs**: 4 (fixed)

---

This is a sophisticated fine-tuning framework implementing JEPA-based representation learning with careful attention to compute efficiency, distributed training, and comprehensive evaluation across diverse NLP tasks.
