# Visual-RLM: Recursive Multimodal Reasoning for Cross-Modal Inference

This research project investigates whether recursive language model (RLM) approaches can improve multimodal reasoning when extended to handle both visual and textual inputs.

## Key Findings

- **Best on Multimodal Integration**: Visual-RLM-Lite achieves **96% accuracy** on questions requiring both image and text integration (vs 88% for direct LVLM)
- **Selective Advantage**: The benefit is task-specific - underperforms on single-modality questions
- **Trade-off Identified**: Recursive decomposition adds complexity that hurts simple tasks but helps complex integration

| Method | Image-only | Text-only | Both | Overall |
|--------|------------|-----------|------|---------|
| Direct-LVLM | 90% | 92% | 88% | 90.0% |
| LVLM-CoT | 78% | 98% | 90% | 88.7% |
| **Visual-RLM-Lite** | 90% | 68% | **96%** | 84.7% |

## Project Structure

```
.
├── src/
│   └── experiment.py       # Main experiment implementation
├── results/
│   ├── all_results.csv     # Complete experiment results
│   ├── summary_stats.json  # Aggregate statistics
│   └── *.png               # Visualizations
├── datasets/               # Downloaded datasets (ScienceQA)
├── code/                   # Reference implementations (RLM, mm-cot)
├── papers/                 # Research papers
├── planning.md            # Research plan
├── REPORT.md              # Full research report
└── README.md              # This file
```

## Quick Start

### Environment Setup

```bash
# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv add openai anthropic datasets pillow numpy pandas scipy matplotlib tenacity requests tqdm

# Set API key
export OPENROUTER_API_KEY="your_key_here"
```

### Run Experiment

```bash
python src/experiment.py
```

This will:
1. Load the ScienceQA dataset
2. Create a stratified test set (150 questions)
3. Run three methods: Direct-LVLM, LVLM-CoT, Visual-RLM-Lite
4. Save results to `results/` directory
5. Generate analysis and visualizations

## Methods

### Direct-LVLM (Baseline)
Single API call with image + question + text context.

### LVLM-CoT (Baseline)
Single API call with chain-of-thought prompting.

### Visual-RLM-Lite (Proposed)
Two-stage recursive approach:
1. **Stage 1**: Generate detailed image description focused on the question
2. **Stage 2**: Reason over combined image description + text context

## Main Takeaway

> Recursive multimodal decomposition is beneficial **specifically** when tasks require integrating information from multiple modalities. For simpler single-modality tasks, direct approaches are more accurate and efficient.

## Future Directions

1. Implement adaptive routing based on question type
2. Test on longer-context multimodal benchmarks
3. Explore full RLM implementation with code execution
4. Add region-based visual analysis

## References

- Zhang et al. (2024). "Recursive Language Models." arXiv:2512.24601
- Zhou et al. (2024). "Visual In-Context Learning for LVLMs." ACL Findings
- Lu et al. (2022). "ScienceQA Benchmark." NeurIPS 2022

---

See `REPORT.md` for the full research report with methodology, detailed results, and analysis.
