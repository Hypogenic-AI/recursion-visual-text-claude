# Downloaded Datasets

This directory contains datasets for the research project on Recursive Language Models for Cross-Modal Inference. Data files are NOT committed to git due to size. Follow the download instructions below.

## Summary

| Dataset | Size | Examples | Task | Source |
|---------|------|----------|------|--------|
| ScienceQA | 657 MB | 21,208 | Multimodal Science QA | HuggingFace |
| A-OKVQA | 1.3 GB | 24,903 | Knowledge-based VQA | HuggingFace |
| InfographicVQA | 1.1 GB | 3,288 (test) | Infographic Understanding | HuggingFace |

---

## Dataset 1: ScienceQA

### Overview
- **Source**: [derek-thomas/ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA)
- **Size**: 21,208 examples (train: 12,726, validation: 4,241, test: 4,241)
- **Format**: HuggingFace Dataset (Arrow)
- **Task**: Multimodal multiple-choice science question answering
- **License**: Non-commercial research only

### Dataset Description
Science Question Answering benchmark from K-12 science curricula. Contains:
- 48.7% have image context
- 48.2% have text context
- 30.8% have both
- 83.9% annotated with lectures
- 90.5% annotated with explanations
- 26 topics, 127 categories, 379 skills

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("derek-thomas/ScienceQA")
dataset.save_to_disk("datasets/scienceqa")
```

### Loading the Dataset

```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/scienceqa")

# Access splits
train = dataset['train']
val = dataset['validation']
test = dataset['test']

# Example item
item = train[0]
print(item['question'])  # Question text
print(item['choices'])   # Answer options
print(item['answer'])    # Correct answer index
print(item['image'])     # PIL Image or None
print(item['lecture'])   # Background lecture text
print(item['solution'])  # Solution explanation
```

### Sample Data

See `samples/scienceqa_samples.json` for example records.

---

## Dataset 2: A-OKVQA

### Overview
- **Source**: [HuggingFaceM4/A-OKVQA](https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA)
- **Size**: 24,903 examples (train: 17,056, validation: 1,145, test: 6,702)
- **Format**: HuggingFace Dataset (Arrow)
- **Task**: Augmented Outside Knowledge Visual Question Answering
- **License**: Apache 2.0

### Dataset Description
A-OKVQA extends VQA to require external knowledge beyond the image. Each example includes:
- Image
- Question
- Multiple choice options
- Direct answers from annotators
- Rationales explaining the reasoning

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("HuggingFaceM4/A-OKVQA")
dataset.save_to_disk("datasets/aokvqa")
```

### Loading the Dataset

```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/aokvqa")

# Example item
item = dataset['train'][0]
print(item['question'])              # Question text
print(item['choices'])               # Answer options
print(item['correct_choice_idx'])    # Correct answer index
print(item['direct_answers'])        # Free-form answers from annotators
print(item['rationales'])            # Reasoning explanations
print(item['image'])                 # PIL Image
```

### Sample Data

See `samples/aokvqa_samples.json` for example records.

---

## Dataset 3: InfographicVQA (Test Split)

### Overview
- **Source**: [lmms-lab/DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA) (InfographicVQA config)
- **Size**: 3,288 test examples
- **Format**: HuggingFace Dataset (Arrow)
- **Task**: Visual question answering on infographics
- **License**: Research use

### Dataset Description
InfographicVQA tests understanding of complex infographics including:
- Charts and graphs
- Statistics visualizations
- Multi-element layouts
- OCR-dependent reasoning

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("lmms-lab/DocVQA", "InfographicVQA", split="test")
dataset.save_to_disk("datasets/infographicvqa_test")
```

### Loading the Dataset

```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/infographicvqa_test")

# Example item
item = dataset[0]
print(item['question'])      # Question text
print(item['answers'])       # Expected answers (None for test)
print(item['image'])         # PIL Image
print(item['ocr'])           # OCR extraction (JSON string)
```

### Sample Data

See `samples/infographicvqa_samples.json` for example records.

---

## Notes

### Relevance to Research Hypothesis

1. **ScienceQA**: Standard benchmark for multimodal reasoning with chain-of-thought annotations. Tests joint text-image reasoning with explanations.

2. **A-OKVQA**: Requires external knowledge beyond image content. Tests models' ability to integrate visual information with world knowledge.

3. **InfographicVQA**: Complex visual documents requiring spatial reasoning and text extraction. Tests recursive visual chunking potential.

### Preprocessing Recommendations

1. **Image Resizing**: Most models expect specific input sizes. Consider dynamic resolution handling (see Qwen2-VL approach).

2. **Text Normalization**: Lectures and solutions may need truncation for context limits.

3. **Answer Format**: ScienceQA uses index-based answers, A-OKVQA has both multiple-choice and free-form.

### Evaluation Metrics

- **ScienceQA**: Accuracy (multiple-choice)
- **A-OKVQA**: Accuracy (MC) and soft accuracy (direct answer)
- **InfographicVQA**: ANLS (Average Normalized Levenshtein Similarity)
