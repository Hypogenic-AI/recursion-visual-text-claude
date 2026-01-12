# Downloaded Papers

This directory contains academic papers relevant to the research hypothesis:
"An RLM extended with visual in-context learning and recursive chunking of both textual and visual elements will outperform standard LLMs and LVLMs on tasks requiring joint text-image reasoning across long or complex inputs."

## Papers

### 1. Recursive Language Models (RLM)
- **File**: [2512.24601_recursive_language_models.pdf](2512.24601_recursive_language_models.pdf)
- **Authors**: Alex L. Zhang, Tim Kraska, Omar Khattab
- **Year**: 2024/2025
- **arXiv**: https://arxiv.org/abs/2512.24601
- **Why Relevant**: Core paper on RLMs - proposes treating long prompts as external environment that LLM can recursively call itself over. Handles inputs up to 2 orders of magnitude beyond context windows.

### 2. Visual In-Context Learning for Large Vision-Language Models (VICL)
- **File**: [2402.11574_visual_in_context_learning.pdf](2402.11574_visual_in_context_learning.pdf)
- **Authors**: Yucheng Zhou, Xiang Li, Qianning Wang, Jianbing Shen
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2402.11574
- **Published**: ACL Findings 2024
- **Why Relevant**: The paper explicitly mentioned in the research hypothesis. Introduces VICL method with Visual Demonstration Retrieval, Intent-Oriented Image Summarization, and Intent-Oriented Demonstration Composition.

### 3. Multimodal Chain-of-Thought Reasoning in Language Models
- **File**: [2302.00923_multimodal_cot.pdf](2302.00923_multimodal_cot.pdf)
- **Authors**: Zhuosheng Zhang, Aston Zhang, Mu Li, Hai Zhao, George Karypis, Alex Smola
- **Year**: 2023 (revised 2024)
- **arXiv**: https://arxiv.org/abs/2302.00923
- **Why Relevant**: Proposes two-stage framework separating rationale generation and answer inference for multimodal CoT. State-of-the-art on ScienceQA with models under 1B parameters.

### 4. Visual CoT: Advancing Multi-Modal Language Models with Dataset and Benchmark
- **File**: [2403.16999_visual_cot_dataset.pdf](2403.16999_visual_cot_dataset.pdf)
- **Authors**: Hao Shao, Shengju Qian, Han Xiao, Guanglu Song, et al.
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2403.16999
- **Published**: NeurIPS 2024 (Spotlight)
- **Why Relevant**: Large-scale Visual CoT dataset (438k Q&A pairs) with intermediate bounding boxes. Multi-turn processing pipeline for dynamic visual focus.

### 5. Qwen2-VL: Enhancing Vision-Language Model's Perception
- **File**: [2409.12191_qwen2_vl.pdf](2409.12191_qwen2_vl.pdf)
- **Authors**: Qwen Team, Alibaba
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2409.12191
- **Why Relevant**: State-of-the-art LVLM with Naive Dynamic Resolution and Multimodal Rotary Position Embedding (M-RoPE). Important baseline for comparison.

### 6. Vision-Guided Chunking for Multimodal Document Understanding
- **File**: [2506.16035_vision_guided_chunking.pdf](2506.16035_vision_guided_chunking.pdf)
- **Authors**: Tripathi et al.
- **Year**: 2025
- **arXiv**: https://arxiv.org/abs/2506.16035
- **Why Relevant**: Directly addresses visual chunking for document understanding. Novel multimodal batch processing framework for RAG with LMMs.

### 7. Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)
- **File**: [2310.03744_llava_improvements.pdf](2310.03744_llava_improvements.pdf)
- **Authors**: Haotian Liu et al.
- **Year**: 2023 (revised 2024)
- **arXiv**: https://arxiv.org/abs/2310.03744
- **Why Relevant**: Systematic study of LVLM design choices. MLP cross-modal connector and academic task data improvements. Important baseline architecture.

### 8. Learn to Explain: Multimodal Reasoning via Thought Chains (ScienceQA)
- **File**: [2209.09513_scienceqa.pdf](2209.09513_scienceqa.pdf)
- **Authors**: Pan Lu, Swaroop Mishra, Tony Xia, et al.
- **Year**: 2022
- **arXiv**: https://arxiv.org/abs/2209.09513
- **Published**: NeurIPS 2022
- **Why Relevant**: Introduces ScienceQA benchmark (21k multimodal questions). First large-scale multimodal dataset with annotated lectures and explanations.

### 9. SPIQA: Dataset for Multimodal Question Answering on Scientific Papers
- **File**: [2407.09413_spiqa.pdf](2407.09413_spiqa.pdf)
- **Authors**: Various
- **Year**: 2024
- **arXiv**: https://arxiv.org/abs/2407.09413
- **Published**: NeurIPS 2024 Datasets Track
- **Why Relevant**: 270K questions for interpreting complex figures and tables in scientific papers. Tests multimodal understanding of research articles.

## Summary Statistics
- **Total Papers**: 9
- **Focus Areas**: RLMs (1), Visual ICL (2), Multimodal CoT (2), VLMs (2), Benchmarks (2)
- **Years**: 2022-2025
- **Key Benchmarks Referenced**: ScienceQA, SPIQA, OOLONG, BrowseComp, Visual CoT
