# Cloned Repositories

This directory contains code repositories relevant to the research project on Recursive Language Models for Cross-Modal Inference.

## Summary

| Repository | Purpose | Location | Key Files |
|------------|---------|----------|-----------|
| RLM | Core RLM implementation | code/rlm/ | rlm/, examples/ |
| Multimodal-CoT | Multimodal reasoning baseline | code/mm-cot/ | main.py, model.py |
| ScienceQA | Benchmark evaluation code | code/scienceqa/ | models/, tools/ |

---

## Repository 1: RLM (Recursive Language Models)

### Overview
- **URL**: https://github.com/alexzhang13/rlm
- **Purpose**: Core implementation of Recursive Language Models
- **Location**: `code/rlm/`
- **License**: MIT

### Description
General plug-and-play inference library for Recursive Language Models (RLMs). This is the official implementation of the paper "Recursive Language Models" (arXiv:2512.24601).

### Key Files and Directories
```
code/rlm/
├── rlm/              # Main RLM library
├── examples/         # Example usage scripts
├── tests/            # Unit tests
├── visualizer/       # Visualization tools
├── docs/             # Documentation
├── pyproject.toml    # Package configuration
└── README.md         # Setup instructions
```

### Usage Notes
- Supports various sandboxes (Python REPL, etc.)
- Requires API keys for LLM providers (OpenAI, etc.)
- See `examples/` for task-specific implementations

### Dependencies
Check `pyproject.toml` for dependencies. Install with:
```bash
cd code/rlm
pip install -e .
```

---

## Repository 2: Multimodal-CoT

### Overview
- **URL**: https://github.com/amazon-science/mm-cot
- **Purpose**: Multimodal Chain-of-Thought reasoning baseline
- **Location**: `code/mm-cot/`
- **License**: Apache 2.0

### Description
Implementation of "Multimodal Chain-of-Thought Reasoning in Language Models" (arXiv:2302.00923). Two-stage framework that separates rationale generation and answer inference.

### Key Files and Directories
```
code/mm-cot/
├── main.py              # Main training/evaluation script
├── model.py             # Model architecture
├── utils_data.py        # Data loading utilities
├── utils_evaluate.py    # Evaluation metrics
├── extract_features.py  # Vision feature extraction
├── run_training.sh      # Training script
├── run_inference.sh     # Inference script
├── data/                # Data handling
├── timm/                # Vision models
└── requirements.txt     # Dependencies
```

### Usage Notes
- Trained on ScienceQA and A-OKVQA
- Uses T5 backbone with vision encoders
- Two-stage training: rationale then answer

### Dependencies
```bash
cd code/mm-cot
pip install -r requirements.txt
```

### Key Commands
```bash
# Training
bash run_training.sh

# Inference
bash run_inference.sh
```

---

## Repository 3: ScienceQA

### Overview
- **URL**: https://github.com/lupantech/ScienceQA
- **Purpose**: Official benchmark code and evaluation
- **Location**: `code/scienceqa/`
- **License**: Apache 2.0 (code), Custom (data)

### Description
Official repository for the ScienceQA benchmark from NeurIPS 2022. Contains evaluation tools, baseline implementations, and data utilities.

### Key Files and Directories
```
code/scienceqa/
├── models/           # Baseline model implementations
├── tools/            # Utility scripts
├── demos/            # Demo notebooks
├── data/             # Data handling scripts
├── results/          # Evaluation results
├── assets/           # Images and figures
└── requirements.txt  # Dependencies
```

### Usage Notes
- Provides evaluation scripts for various models
- Includes GPT-3/ChatGPT prompting templates
- Contains data exploration tools

### Dependencies
```bash
cd code/scienceqa
pip install -r requirements.txt
```

---

## Integration Notes

### Extending RLM for Visual Modality

The RLM repository currently handles text-only contexts. To extend for visual modality:

1. **Environment Extension**: Modify the REPL environment to handle image variables
2. **Chunking Strategy**: Implement visual chunking (e.g., grid-based, attention-based)
3. **Sub-call Interface**: Add capability to invoke LVLMs for image snippets

### Baseline Comparisons

For experimental comparison:

1. **Direct LVLM**: Use Multimodal-CoT model without modifications
2. **RLM (text-only)**: Use RLM repo for text contexts, compare with visual extension
3. **Two-stage Baseline**: Use MM-CoT's two-stage approach as structured reasoning baseline

### Evaluation Pipeline

Use ScienceQA repository's evaluation scripts:
```python
# From code/scienceqa/tools/
from evaluate import evaluate_scienceqa
results = evaluate_scienceqa(predictions, gold_answers)
```

---

## Quick Start

### Setup All Repositories
```bash
# Install RLM
cd code/rlm && pip install -e . && cd ../..

# Install Multimodal-CoT dependencies
cd code/mm-cot && pip install -r requirements.txt && cd ../..

# Install ScienceQA dependencies
cd code/scienceqa && pip install -r requirements.txt && cd ../..
```

### Run RLM Example
```python
from rlm import RLM
# See code/rlm/examples/ for usage
```

### Run Multimodal-CoT Training
```bash
cd code/mm-cot
bash run_training.sh
```
