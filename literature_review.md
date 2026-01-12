# Literature Review: Recursive Language Models for Cross-Modal Inference

## Research Hypothesis
An RLM extended with visual in-context learning (as in Zhou, Y., Li, X., Wang, Q., & Shen, J., 2024) and recursive chunking of both textual and visual elements will outperform standard LLMs and LVLMs on tasks requiring joint text-image reasoning across long or complex inputs.

---

## 1. Research Area Overview

This research sits at the intersection of three active areas:
1. **Recursive Language Models (RLMs)** - Novel inference paradigm for handling arbitrarily long inputs
2. **Visual In-Context Learning (VICL)** - Enhancing ICL capabilities in vision-language models
3. **Multimodal Chain-of-Thought Reasoning** - Structured reasoning across text and image modalities

The core insight is that current LLMs and LVLMs suffer from "context rot" - performance degrades as input length increases. RLMs address this by treating the input as an external environment that can be programmatically examined and recursively processed. Extending this to multi-modal inputs (text + images) is unexplored territory.

---

## 2. Key Papers

### 2.1 Recursive Language Models (Zhang, Kraska, Khattab, 2024)
**arXiv:2512.24601**

**Key Contribution**: Introduces RLMs - a general inference paradigm where long prompts are treated as external environment variables that the LLM interacts with via a Python REPL.

**Methodology**:
- Load input prompt as variable in REPL environment
- LLM writes code to peek into, decompose, and recursively call itself over snippets
- Separates neural processing from data management

**Key Results**:
- Handles inputs 2 orders of magnitude beyond context windows (up to 10M+ tokens)
- On OOLONG-Pairs (quadratic complexity): GPT-5 alone scores <0.1% F1, RLM(GPT-5) achieves 58.00% F1
- On BrowseComp-Plus (1K docs): RLM outperforms summarization/retrieval baselines by 29%+

**Datasets Used**: S-NIAH, OOLONG, OOLONG-Pairs, BrowseComp-Plus, LongBench-v2 CodeQA

**Relevance**: Core framework to extend. "The context can, in theory, be any modality that can be loaded into memory."

---

### 2.2 Visual In-Context Learning for LVLMs (Zhou et al., 2024)
**arXiv:2402.11574 | ACL Findings 2024**

**Key Contribution**: Novel VICL method addressing cross-modal interaction challenges in LVLMs.

**Three Components**:
1. **Visual Demonstration Retrieval**: "Retrieval & Rerank" paradigm using ViT encoder + CLIP cross-modal reranking
2. **Intent-Oriented Image Summarization**: Generate summaries with task intent and task-specific visual parsing
3. **Intent-Oriented Demonstration Composition**: Replace images with summaries to reduce tokens and enable pure language interactions

**Key Insight**: Visual-language interactions occur at deeper LVLM layers, making cross-modal ICL difficult. Converting visual demonstrations to language-based summaries alleviates this.

**Datasets Used**: Five visual reasoning datasets (not specified in abstract)

**Code Available**: Not mentioned

**Relevance**: Directly referenced in hypothesis. Image summarization approach could integrate with RLM chunking.

---

### 2.3 Multimodal Chain-of-Thought Reasoning (Zhang et al., 2023)
**arXiv:2302.00923 | TMLR 2024**

**Key Contribution**: Two-stage framework separating rationale generation and answer inference for multimodal CoT.

**Methodology**:
- Stage 1: Generate rationale using text + vision features
- Stage 2: Infer answer using rationale + multimodal information
- Fuses vision and language representations via fine-tuning

**Key Results**:
- Model under 1B parameters achieves SOTA on ScienceQA
- Mitigates hallucination compared to text-only rationale generation
- Enhances convergence speed

**Datasets Used**: ScienceQA, A-OKVQA

**Code Available**: https://github.com/amazon-science/mm-cot

**Relevance**: Two-stage rationale approach could complement recursive chunking strategy.

---

### 2.4 Visual CoT Dataset and Benchmark (Shao et al., 2024)
**arXiv:2403.16999 | NeurIPS 2024 Spotlight**

**Key Contribution**: Large-scale dataset (438k Q&A pairs) with intermediate bounding boxes highlighting key regions for answering questions. ~98k pairs have detailed reasoning steps.

**Methodology**:
- Multi-turn processing pipeline for dynamic visual focus
- Bounding boxes as visual chain-of-thought context
- Five domains: chart, text/doc, general VQA, fine-grained understanding, relation reasoning

**Key Insight**: MLLMs struggle when key information is in small regions of high-resolution images. Dynamic focus on visual inputs improves interpretability and accuracy.

**Source Datasets**: TextVQA, TextCaps, DocVQA, DUDE, Birds-200-2011, Flickr30k, Visual7W, InfographicsVQA, VSR, GQA, OpenImages

**Code Available**: Yes (website mentioned)

**Relevance**: Dataset provides visual CoT annotations that could train recursive visual chunking.

---

### 2.5 Vision-Guided Chunking (Tripathi et al., 2025)
**arXiv:2506.16035**

**Key Contribution**: Multimodal batch processing framework for RAG that maintains semantic coherence and structural integrity across page boundaries.

**Methodology**:
- Process PDFs in batches using LMMs (Gemini-2.5-Pro)
- Vision-guided pipeline maintains contextual relationships across pages
- Addresses limitations of fixed-size and sentence-based chunking

**Key Results**:
- Text-centric RAG variant: +22.5 ANLS improvement
- Visual variant: +5.0 ANLS without OCR

**Datasets Used**: MP-DocVQA, DUDE, InfographicVQA

**Relevance**: Directly addresses visual chunking challenge. Framework could integrate with RLM recursive processing.

---

### 2.6 Qwen2-VL (Qwen Team, 2024)
**arXiv:2409.12191**

**Key Contribution**: State-of-the-art LVLM with novel architectural innovations.

**Key Features**:
- **Naive Dynamic Resolution**: Process images of varying resolutions into different numbers of visual tokens
- **M-RoPE**: Multimodal Rotary Position Embedding for text, image, and video positional fusion
- Long context handling with dynamic FPS for videos

**Key Results**: Qwen2-VL-72B comparable to GPT-4o and Claude3.5-Sonnet across multimodal benchmarks

**Relevance**: Strong baseline LVLM for comparison. M-RoPE approach to multimodal position encoding may inform recursive chunking.

---

### 2.7 ScienceQA Benchmark (Lu et al., 2022)
**arXiv:2209.09513 | NeurIPS 2022**

**Key Contribution**: First large-scale multimodal dataset with annotated lectures and explanations.

**Dataset Stats**:
- 21,208 multimodal multiple-choice questions
- 48.7% have image context, 48.2% have text context, 30.8% have both
- 83.9% annotated with lectures, 90.5% with explanations
- 26 topics, 127 categories, 379 skills

**Relevance**: Standard benchmark for multimodal reasoning evaluation.

---

## 3. Common Methodologies

### 3.1 Chunking Strategies
| Approach | Description | Used In |
|----------|-------------|---------|
| Fixed-size | Segment into fixed-length pieces | Traditional RAG |
| Sentence-based | Use natural breakpoints | Traditional RAG |
| Recursive | Programmatically decompose and recurse | RLM |
| Vision-guided | Use LMM to maintain semantic coherence | Vision-Guided Chunking |

### 3.2 Cross-Modal Fusion
| Approach | Description | Used In |
|----------|-------------|---------|
| Early fusion | Concatenate features before processing | LLaVA |
| Late fusion | Process modalities separately, combine later | Multimodal-CoT |
| Query-based | Use learnable queries (Q-Former) | BLIP-2 |
| Text substitution | Replace images with summaries | VICL |

### 3.3 Reasoning Paradigms
| Paradigm | Description | Effective For |
|----------|-------------|---------------|
| Zero-shot CoT | Add "Let's think step by step" | Simple reasoning |
| Few-shot CoT | Provide demonstration examples | Complex reasoning |
| Two-stage CoT | Separate rationale generation and inference | Hallucination reduction |
| Recursive CoT | Decompose and recurse over subproblems | Long context |

---

## 4. Standard Baselines

1. **Direct LLM/LVLM Call**: Feed entire input directly
2. **Summary Agent**: Iteratively summarize context when full
3. **CodeAct + BM25**: ReAct loop with code execution and retrieval
4. **Compaction**: Repeatedly summarize exceeding context
5. **RAG with Fixed Chunking**: Retrieve relevant chunks

---

## 5. Evaluation Metrics

| Metric | Used For | Papers |
|--------|----------|--------|
| Accuracy | Multiple choice QA | ScienceQA, LongBench |
| F1 Score | Information aggregation | OOLONG-Pairs |
| ANLS | Document VQA | DocVQA, InfographicVQA |
| Exact Match | Factual retrieval | NIAH tasks |

---

## 6. Datasets in the Literature

### Primary Datasets for Evaluation

| Dataset | Size | Task | Complexity | Source |
|---------|------|------|------------|--------|
| ScienceQA | 21k | Multimodal QA | Medium | HuggingFace |
| SPIQA | 270k | Scientific Paper QA | High | NeurIPS 2024 |
| Visual CoT | 438k | Visual Reasoning | Variable | NeurIPS 2024 |
| OOLONG | Variable | Information Aggregation | Linear | Bertsch et al. |
| DocVQA | 50k+ | Document QA | Medium | HuggingFace |

### Complexity Characteristics

- **Constant**: Needle-in-haystack (NIAH) - answer depends on single item
- **Linear**: OOLONG - answer depends on all items
- **Quadratic**: OOLONG-Pairs - answer depends on all pairs of items

---

## 7. Gaps and Opportunities

### 7.1 Identified Gaps
1. **No RLM + Vision Integration**: RLM paper notes multimodal extension is "in theory" possible but unexplored
2. **Visual Chunking is Primitive**: Current approaches use fixed grids or simple resizing
3. **Cross-Modal Recursion Undefined**: How to recursively process interleaved text-image inputs?
4. **Evaluation Benchmarks Limited**: Few benchmarks test truly long multimodal inputs

### 7.2 Research Opportunities
1. Extend RLM REPL environment to handle image variables
2. Implement recursive visual chunking (e.g., zoom into regions of interest)
3. Combine VICL's intent-oriented summarization with RLM's recursive decomposition
4. Create evaluation tasks with quadratic text-image complexity

---

## 8. Recommendations for Experiment Design

### 8.1 Recommended Datasets
1. **ScienceQA** - Standard multimodal reasoning benchmark, well-supported
2. **Visual CoT** - Provides visual chain-of-thought annotations for training
3. **DocVQA/InfographicVQA** - Tests document understanding with visual elements

### 8.2 Recommended Baselines
1. **Qwen2-VL** - Current SOTA open LVLM
2. **LLaVA-1.5** - Standard baseline, well-understood
3. **Multimodal-CoT** - Two-stage approach for comparison
4. **Direct LVLM** - Raw model without scaffolding

### 8.3 Recommended Metrics
- **Accuracy** for multiple-choice tasks
- **ANLS** for document QA
- **F1** for complex aggregation
- **Cost per query** for efficiency comparison

### 8.4 Methodological Considerations
1. Control for model size - compare same-size models
2. Track token cost - RLM efficiency varies by task complexity
3. Test at multiple context lengths - verify scaling behavior
4. Include both constant and scaling complexity tasks

---

## 9. Key Code Resources

| Resource | URL | Purpose |
|----------|-----|---------|
| RLM Implementation | https://github.com/alexzhang13/rlm | Core RLM inference library |
| Multimodal-CoT | https://github.com/amazon-science/mm-cot | Two-stage reasoning baseline |
| ScienceQA | https://github.com/lupantech/ScienceQA | Benchmark data and code |
| Visual CoT | Project page (see paper) | Dataset and models |

---

## 10. Summary

The research hypothesis is well-supported by the literature. Key findings:

1. **RLMs demonstrate dramatic improvements** on long-context tasks by treating inputs as external environment
2. **VICL shows visual demonstrations can be converted to language** to improve cross-modal ICL
3. **Two-stage reasoning (rationale then answer)** reduces hallucination in multimodal tasks
4. **Visual chunking for documents** shows promise but is not yet integrated with recursive approaches
5. **The combination of RLM + visual modality** is explicitly noted as unexplored but theoretically possible

The proposed research would be the first to:
- Extend RLM's recursive paradigm to multi-modal inputs
- Implement hierarchical visual chunking integrated with text processing
- Evaluate on tasks requiring joint text-image reasoning at scale
