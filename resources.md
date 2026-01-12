# Resources Catalog

This document catalogs all resources gathered for the research project:
**"Recursive Language Models for Cross-Modal Inference: Integrating Visual and Textual Recursion"**

## Summary

| Resource Type | Count | Location |
|---------------|-------|----------|
| Papers | 9 | papers/ |
| Datasets | 3 | datasets/ |
| Code Repositories | 3 | code/ |

---

## Papers

**Total papers downloaded: 9**

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Recursive Language Models | Zhang, Kraska, Khattab | 2024 | papers/2512.24601_recursive_language_models.pdf | Core RLM paper - handles 10M+ tokens |
| Visual In-Context Learning for LVLMs | Zhou, Li, Wang, Shen | 2024 | papers/2402.11574_visual_in_context_learning.pdf | VICL method - ACL 2024 |
| Multimodal Chain-of-Thought Reasoning | Zhang et al. | 2023 | papers/2302.00923_multimodal_cot.pdf | Two-stage CoT framework |
| Visual CoT Dataset | Shao et al. | 2024 | papers/2403.16999_visual_cot_dataset.pdf | 438k Q&A pairs - NeurIPS Spotlight |
| Qwen2-VL | Qwen Team | 2024 | papers/2409.12191_qwen2_vl.pdf | SOTA LVLM with M-RoPE |
| Vision-Guided Chunking | Tripathi et al. | 2025 | papers/2506.16035_vision_guided_chunking.pdf | Multimodal chunking for RAG |
| LLaVA-1.5 Improvements | Liu et al. | 2023 | papers/2310.03744_llava_improvements.pdf | LVLM design study |
| ScienceQA | Lu et al. | 2022 | papers/2209.09513_scienceqa.pdf | Benchmark - NeurIPS 2022 |
| SPIQA | Various | 2024 | papers/2407.09413_spiqa.pdf | Scientific Paper QA - 270K questions |

See `papers/README.md` for detailed descriptions.

---

## Datasets

**Total datasets downloaded: 3**

| Name | Source | Size | Examples | Task | Location |
|------|--------|------|----------|------|----------|
| ScienceQA | HuggingFace | 657 MB | 21,208 | Multimodal Science QA | datasets/scienceqa/ |
| A-OKVQA | HuggingFace | 1.3 GB | 24,903 | Knowledge-based VQA | datasets/aokvqa/ |
| InfographicVQA | HuggingFace | 1.1 GB | 3,288 | Infographic Understanding | datasets/infographicvqa_test/ |

See `datasets/README.md` for detailed descriptions and download instructions.

---

## Code Repositories

**Total repositories cloned: 3**

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| RLM | github.com/alexzhang13/rlm | Core RLM inference library | code/rlm/ |
| Multimodal-CoT | github.com/amazon-science/mm-cot | Two-stage multimodal reasoning | code/mm-cot/ |
| ScienceQA | github.com/lupantech/ScienceQA | Benchmark evaluation code | code/scienceqa/ |

See `code/README.md` for detailed descriptions and usage instructions.

---

## Resource Gathering Notes

### Search Strategy

1. **Literature Search**:
   - Primary sources: arXiv, Semantic Scholar, Papers with Code
   - Keywords: "Recursive Language Models", "Visual In-Context Learning", "Multimodal CoT", "Long Context VLM"
   - Focus: 2022-2025 publications, highly cited works

2. **Dataset Search**:
   - Primary source: HuggingFace Datasets
   - Criteria: Multimodal Q&A, reasoning required, publicly available
   - Selected established benchmarks used across multiple papers

3. **Code Search**:
   - Primary source: GitHub
   - Criteria: Official implementations, actively maintained, compatible licenses
   - Cloned with `--depth 1` to minimize size

### Selection Criteria

**Papers**: Selected based on:
- Direct relevance to RLMs or visual in-context learning
- Citation count and venue prestige
- Availability of code/datasets
- Recency (preference for 2024-2025)

**Datasets**: Selected based on:
- Established benchmarks (reproducibility)
- Multimodal content (images + text)
- Reasoning requirements (not just recognition)
- Manageable size (< 2GB each)

**Code**: Selected based on:
- Official implementations preferred
- Clean, documented codebase
- Active maintenance
- Permissive licensing

### Challenges Encountered

1. **Visual CoT Dataset**: HuggingFace version has schema inconsistencies across splits. Alternative: Use GitHub repo directly.

2. **Large Dataset Sizes**: Full DocVQA training set is very large. Solution: Downloaded test/validation splits only.

3. **Paper Access**: All key papers available on arXiv - no paywall issues.

### Gaps and Workarounds

1. **No RLM + Vision Implementation**: The RLM repo is text-only. The research will need to extend this.

2. **Limited Long-Context Multimodal Data**: Most benchmarks test short contexts. May need to create synthetic long-context test cases.

3. **OOLONG Dataset**: Not publicly available in standard format. Covered through RLM paper's description.

---

## Recommendations for Experiment Design

Based on gathered resources, recommended approach:

### 1. Primary Dataset(s)

**ScienceQA** (primary)
- Well-established benchmark
- Has both image and text contexts
- Provides chain-of-thought annotations
- Multiple baselines available for comparison

**A-OKVQA** (secondary)
- Tests knowledge integration
- Has rationale annotations
- Good for testing reasoning depth

### 2. Baseline Methods

| Method | Implementation | Notes |
|--------|----------------|-------|
| Direct LVLM | Use Qwen2-VL API | Baseline without scaffolding |
| Multimodal-CoT | code/mm-cot/ | Two-stage rationale approach |
| RLM (text-only) | code/rlm/ | Text context baseline |
| Summary Agent | Implement from RLM paper | Context compaction baseline |

### 3. Evaluation Metrics

| Dataset | Metric | Implementation |
|---------|--------|----------------|
| ScienceQA | Accuracy | code/scienceqa/tools/ |
| A-OKVQA | Accuracy + Soft Accuracy | HuggingFace evaluate |
| InfographicVQA | ANLS | Standard implementation |

### 4. Proposed Experiment Structure

**Phase 1**: Baseline Establishment
- Evaluate Qwen2-VL on all datasets
- Evaluate Multimodal-CoT on ScienceQA
- Document baseline performance

**Phase 2**: RLM Text Extension
- Apply RLM to text-heavy examples
- Compare with direct LVLM on long text contexts

**Phase 3**: Visual RLM Development
- Extend RLM environment for image handling
- Implement visual chunking strategies
- Test on multimodal examples

**Phase 4**: Full Evaluation
- Compare Visual RLM vs baselines
- Analyze performance by context length
- Document efficiency (cost per query)

---

## File Structure Summary

```
project-root/
├── papers/                          # Downloaded PDFs
│   ├── README.md                    # Paper catalog
│   └── *.pdf                        # 9 papers
├── datasets/                        # Downloaded datasets
│   ├── README.md                    # Dataset documentation
│   ├── .gitignore                   # Exclude data from git
│   ├── samples/                     # Small sample files
│   │   ├── scienceqa_samples.json
│   │   ├── aokvqa_samples.json
│   │   └── infographicvqa_samples.json
│   ├── scienceqa/                   # HuggingFace dataset
│   ├── aokvqa/                      # HuggingFace dataset
│   └── infographicvqa_test/         # HuggingFace dataset
├── code/                            # Cloned repositories
│   ├── README.md                    # Repository documentation
│   ├── rlm/                         # RLM implementation
│   ├── mm-cot/                      # Multimodal-CoT
│   └── scienceqa/                   # ScienceQA benchmark
├── literature_review.md             # Comprehensive lit review
├── resources.md                     # This file
└── .resource_finder_complete        # Completion marker
```

---

## Next Steps for Experiment Runner

1. **Environment Setup**:
   ```bash
   # Install dependencies
   pip install datasets transformers torch
   cd code/rlm && pip install -e .
   cd ../mm-cot && pip install -r requirements.txt
   ```

2. **Data Verification**:
   ```python
   from datasets import load_from_disk
   scienceqa = load_from_disk("datasets/scienceqa")
   print(f"Loaded {len(scienceqa['train'])} training examples")
   ```

3. **Baseline Evaluation**:
   - Start with ScienceQA evaluation using existing MM-CoT code
   - Document baseline performance before modifications

4. **Implementation**:
   - Study RLM codebase for extension points
   - Design visual environment extension
   - Implement and evaluate
