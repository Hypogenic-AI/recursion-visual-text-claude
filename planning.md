# Research Plan: Recursive Language Models for Cross-Modal Inference

## Research Question

Can an RLM (Recursive Language Model) architecture extended with visual in-context learning and recursive processing of both textual and visual elements outperform standard LLMs and LVLMs on tasks requiring joint text-image reasoning?

**Specific Hypothesis**: An RLM that recursively decomposes multimodal inputs (text + images) will achieve higher accuracy than direct LVLM calls on multimodal reasoning benchmarks, particularly when questions require integrating information from both visual and textual contexts.

## Background and Motivation

### Why This Research is Important

1. **Context Length Limitations**: Current LVLMs suffer from "context rot" - performance degradation as input length/complexity increases
2. **Multimodal Reasoning Gap**: Joint text-image reasoning remains challenging, especially for complex or long inputs
3. **Unexplored Territory**: The RLM paper explicitly notes that multimodal extension is "in theory possible but unexplored"

### Literature Insights

From the literature review:
- RLMs achieve dramatic improvements on long-context tasks (e.g., 58% F1 vs <0.1% for GPT-5 alone on OOLONG-Pairs)
- VICL shows that converting visual demonstrations to language summaries improves cross-modal ICL
- Two-stage reasoning (rationale then answer) reduces hallucination in multimodal tasks
- Visual CoT with dynamic focus on image regions improves accuracy

### Gap Being Addressed

No prior work has combined:
1. RLM's recursive decomposition paradigm
2. Visual in-context learning / image summarization
3. Integrated text-image chunking for complex reasoning

## Hypothesis Decomposition

### Primary Hypothesis (H1)
Visual-RLM outperforms direct LVLM on multimodal reasoning tasks.

### Sub-hypotheses

**H1a**: Recursive visual chunking (decomposing images into regions of interest) improves accuracy over processing whole images.

**H1b**: Combining text context (lectures, hints) with visual context through recursive processing improves accuracy compared to flat concatenation.

**H1c**: The benefit of Visual-RLM is more pronounced for questions that require integrating both text and image information.

## Proposed Methodology

### Approach Overview

Given the complexity of implementing a full RLM visual extension and the constraints of this research session, I will implement a **simplified Visual-RLM approach** that tests the core hypothesis:

1. **Visual-RLM-Lite**: A recursive multimodal reasoning system that:
   - Uses an LVLM (via API) to describe/analyze images
   - Uses an LLM to recursively reason over text + image descriptions
   - Can request focused analysis of image regions when needed
   - Integrates text context (lectures, hints) in a structured manner

2. **Comparison Baselines**:
   - Direct LVLM call (zero-shot)
   - LVLM + Chain-of-Thought prompting
   - Text-only reasoning (for text-only questions)

### Experimental Steps

#### Step 1: Environment Setup (10 min)
- Create isolated Python environment with uv
- Install required packages (openai, anthropic, datasets, PIL, numpy, pandas)
- Verify API access and dataset loading

#### Step 2: Dataset Preparation (15 min)
- Load ScienceQA dataset (primary benchmark)
- Filter to create stratified test sets:
  - Image-only questions (~100 samples)
  - Text-only questions (~100 samples)
  - Image+Text questions (~100 samples)
- Extract sample images and verify format

#### Step 3: Baseline Implementation (30 min)
- Implement direct LVLM baseline using Claude/GPT-4V API
- Implement CoT prompting baseline
- Test on small subset to verify pipeline

#### Step 4: Visual-RLM-Lite Implementation (45 min)
- Implement image description generation
- Implement recursive reasoning loop that:
  1. Analyzes question to identify information needs
  2. Requests image analysis if visual information needed
  3. Integrates text context (lectures, hints) when available
  4. Reasons step-by-step to final answer
- Add ability to request focused region analysis

#### Step 5: Experimental Evaluation (45 min)
- Run all methods on stratified test sets
- Collect predictions and confidence scores
- Track API costs and latency

#### Step 6: Analysis and Reporting (30 min)
- Calculate accuracy by method and question type
- Statistical significance testing (McNemar's test)
- Error analysis on failure cases
- Generate visualizations

### Baselines

| Baseline | Description | Purpose |
|----------|-------------|---------|
| Direct-LVLM | Single API call with image + question | Lower bound for LVLM capability |
| LVLM-CoT | LVLM with "think step by step" | Standard reasoning enhancement |
| Text-Only | LLM with only text context | Ablation for visual contribution |
| Visual-RLM-Lite | Proposed recursive approach | Test hypothesis |

### Evaluation Metrics

**Primary Metric**: Accuracy (multiple choice)
- Simple, interpretable, standard for ScienceQA

**Secondary Metrics**:
- Accuracy by question type (image-only, text-only, both)
- Accuracy by subject (natural science, social science, language)
- API cost per question
- Response latency

### Statistical Analysis Plan

1. **Overall Comparison**: McNemar's test for paired accuracy comparison
2. **Per-Category Analysis**: Chi-square test for differences across categories
3. **Confidence Intervals**: 95% CI using bootstrap (n=1000)
4. **Effect Size**: Cohen's h for proportion differences
5. **Significance Level**: α = 0.05 (Bonferroni corrected for multiple comparisons)

## Expected Outcomes

### Supporting the Hypothesis
- Visual-RLM-Lite achieves >5% absolute accuracy improvement over Direct-LVLM
- Improvement is largest on questions requiring both text and image
- Statistical significance (p < 0.05) on primary comparison

### Refuting the Hypothesis
- No significant improvement or Visual-RLM underperforms
- Recursive overhead does not justify performance gains
- Direct LVLM + CoT matches Visual-RLM performance

### Possible Confounds
- Question difficulty varies across types
- Some questions may be solvable without images
- API model version/behavior may vary during experiment

## Timeline and Milestones

| Phase | Duration | Milestone |
|-------|----------|-----------|
| Environment Setup | 10 min | Working Python environment, datasets loaded |
| Data Preparation | 15 min | 300 stratified test samples ready |
| Baselines | 30 min | Direct-LVLM and CoT baselines working |
| Visual-RLM | 45 min | Visual-RLM-Lite implemented and tested |
| Experiments | 45 min | All methods evaluated on test sets |
| Analysis | 30 min | Results analyzed, REPORT.md complete |

**Total Estimated Time**: ~3 hours

## Potential Challenges

1. **API Rate Limits**: May need to batch requests and add delays
   - Mitigation: Use exponential backoff, cache responses

2. **Image Processing**: ScienceQA images may have inconsistent formats
   - Mitigation: Verify image loading early, handle None gracefully

3. **Cost Management**: LVLM calls are expensive
   - Mitigation: Use subset of data, estimate costs before full run

4. **Model Consistency**: API model behavior may vary
   - Mitigation: Record model versions, use temperature=0

## Success Criteria

**Minimum Success**:
- Complete experimental pipeline runs without errors
- Results for all baselines and Visual-RLM collected
- Statistical analysis performed and documented

**Target Success**:
- Visual-RLM shows measurable improvement (>3% accuracy)
- Clear insights into when recursive approach helps
- Reproducible methodology documented

**Stretch Success**:
- Statistically significant improvement (p < 0.05)
- Novel insights into multimodal recursive reasoning
- Clear recommendations for future work

## Resource Requirements

### APIs
- OpenAI API (gpt-4o or gpt-4.1 for vision)
- Anthropic API (claude-sonnet-4-5 for vision) - fallback

### Compute
- CPU sufficient (API-based inference)
- ~8GB RAM for dataset handling

### Estimated API Costs
- ~300 questions × 4 methods × ~$0.02/call = ~$24
- Buffer for debugging and reruns: ~$40 total

## Implementation Notes

### Model Selection
- Primary: OpenAI GPT-4o (reliable, documented vision capability)
- Fallback: Claude Sonnet 4.5 (strong multimodal reasoning)

### API Integration Pattern
```python
# Pseudocode for Visual-RLM-Lite
def visual_rlm_lite(question, image, text_context):
    # Step 1: Generate image description
    image_desc = lvlm_describe(image, question)

    # Step 2: Recursive reasoning
    reasoning_context = f"""
    Question: {question}
    Image Description: {image_desc}
    Background Text: {text_context}
    """

    # Step 3: If needed, get focused analysis
    if needs_detail(reasoning_context):
        focused = lvlm_focus(image, specific_query)
        reasoning_context += f"\nFocused Analysis: {focused}"

    # Step 4: Generate answer with chain-of-thought
    answer = llm_reason(reasoning_context)
    return answer
```

This plan prioritizes generating meaningful results within the session constraints while testing the core hypothesis about recursive multimodal reasoning.
