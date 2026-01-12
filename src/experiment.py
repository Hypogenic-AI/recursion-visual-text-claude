"""
Visual-RLM Experiment: Testing recursive multimodal reasoning.

This module implements the experimental framework for testing whether
recursive visual-language reasoning outperforms direct LVLM approaches
on multimodal question answering tasks.
"""

import os
import json
import base64
import random
import time
from io import BytesIO
from typing import Any
from dataclasses import dataclass, field, asdict
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_from_disk
from tqdm import tqdm
from tenacity import retry, wait_exponential, stop_after_attempt

# Use OpenRouter for access to multiple models
import requests

# Configuration
SEED = 42
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model configurations (using OpenRouter)
LVLM_MODEL = "openai/gpt-4o"  # Vision-capable model
LLM_MODEL = "openai/gpt-4o"   # Text-only reasoning

# Set random seeds
random.seed(SEED)
np.random.seed(SEED)


@dataclass
class ExperimentResult:
    """Stores results from a single experiment trial."""
    question_id: int
    question: str
    choices: list[str]
    correct_answer: int
    predicted_answer: int
    method: str
    is_correct: bool
    has_image: bool
    has_text_context: bool
    subject: str
    response_text: str
    latency_ms: float
    tokens_used: int = 0
    error: str = ""


@dataclass
class ExperimentConfig:
    """Configuration for the experiment."""
    seed: int = SEED
    n_samples_per_type: int = 50  # Samples per question type
    models: dict = field(default_factory=lambda: {
        "lvlm": LVLM_MODEL,
        "llm": LLM_MODEL
    })
    temperature: float = 0.0
    max_tokens: int = 1024


def encode_image_base64(image: Image.Image) -> str:
    """Encode PIL image to base64 string."""
    buffered = BytesIO()
    # Convert to RGB if needed
    if image.mode in ('RGBA', 'P'):
        image = image.convert('RGB')
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


@retry(wait=wait_exponential(min=1, max=30), stop=stop_after_attempt(3))
def call_openrouter(
    messages: list[dict],
    model: str = LVLM_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> tuple[str, int]:
    """
    Call OpenRouter API with retry logic.

    Returns:
        Tuple of (response_text, tokens_used)
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://research.example.com",
        "X-Title": "Visual-RLM Research"
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    response = requests.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120
    )

    if response.status_code != 200:
        raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")

    result = response.json()

    content = result["choices"][0]["message"]["content"]
    tokens = result.get("usage", {}).get("total_tokens", 0)

    return content, tokens


def extract_answer(response: str, num_choices: int) -> int:
    """
    Extract the predicted answer index from model response.

    Looks for patterns like "Answer: A", "The answer is B", or just "A"
    """
    response_lower = response.lower().strip()

    # Map letters to indices
    letter_map = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4}

    # Try to find explicit answer patterns
    patterns = [
        r'answer[:\s]+([a-e])',
        r'answer is[:\s]+([a-e])',
        r'correct answer[:\s]+([a-e])',
        r'\(([a-e])\)',
        r'^([a-e])[\.\)\s]',
    ]

    import re
    for pattern in patterns:
        match = re.search(pattern, response_lower)
        if match:
            letter = match.group(1)
            if letter in letter_map and letter_map[letter] < num_choices:
                return letter_map[letter]

    # Look for the last standalone letter that's a valid choice
    letters_found = re.findall(r'\b([a-e])\b', response_lower)
    for letter in reversed(letters_found):
        if letter in letter_map and letter_map[letter] < num_choices:
            return letter_map[letter]

    # Default to first choice if nothing found
    return 0


class BaselineDirectLVLM:
    """
    Baseline: Direct LVLM call with image and question.

    Simply passes the image (if any) and question to the LVLM in a single call.
    """

    def __init__(self, model: str = LVLM_MODEL, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.name = "Direct-LVLM"

    def predict(
        self,
        question: str,
        choices: list[str],
        image: Image.Image | None = None,
        text_context: str = ""
    ) -> tuple[int, str, int]:
        """
        Make a prediction for the given question.

        Returns:
            Tuple of (predicted_index, response_text, tokens_used)
        """
        # Format choices
        choice_str = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

        # Build prompt
        prompt = f"""Answer the following multiple choice question.

Question: {question}

{f'Background information: {text_context}' if text_context else ''}

Choices:
{choice_str}

Respond with just the letter of the correct answer (A, B, C, etc.)."""

        # Build messages
        if image is not None:
            img_b64 = encode_image_base64(image)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_b64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        response, tokens = call_openrouter(
            messages,
            model=self.model,
            temperature=self.temperature
        )

        predicted = extract_answer(response, len(choices))
        return predicted, response, tokens


class BaselineLVLMCoT:
    """
    Baseline: LVLM with Chain-of-Thought prompting.

    Asks the model to think step by step before answering.
    """

    def __init__(self, model: str = LVLM_MODEL, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.name = "LVLM-CoT"

    def predict(
        self,
        question: str,
        choices: list[str],
        image: Image.Image | None = None,
        text_context: str = ""
    ) -> tuple[int, str, int]:
        """Make a prediction using chain-of-thought reasoning."""
        choice_str = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

        prompt = f"""Answer the following multiple choice question. Think step by step before giving your final answer.

Question: {question}

{f'Background information: {text_context}' if text_context else ''}

Choices:
{choice_str}

Let's think through this step by step:
1. First, identify the key information in the question and image (if present).
2. Then, analyze each choice.
3. Finally, determine the correct answer.

After your reasoning, state your final answer as "Answer: X" where X is the letter."""

        if image is not None:
            img_b64 = encode_image_base64(image)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_b64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        response, tokens = call_openrouter(
            messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=2048  # Allow more tokens for reasoning
        )

        predicted = extract_answer(response, len(choices))
        return predicted, response, tokens


class VisualRLMLite:
    """
    Visual-RLM-Lite: Recursive multimodal reasoning.

    This method:
    1. First generates a detailed description/analysis of the image
    2. Then reasons over the combined text + image description
    3. Can request additional focused analysis if needed

    This simulates the RLM paradigm of recursive decomposition.
    """

    def __init__(self, model: str = LVLM_MODEL, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.name = "Visual-RLM-Lite"

    def _describe_image(
        self,
        image: Image.Image,
        question: str
    ) -> tuple[str, int]:
        """Generate a detailed description of the image relevant to the question."""
        img_b64 = encode_image_base64(image)

        prompt = f"""Analyze this image carefully. The user needs to answer the following question:
"{question}"

Provide a detailed description of the image that would help answer this question. Include:
1. Main elements/objects visible
2. Text or labels if any
3. Spatial relationships
4. Any numbers, data, or specific details
5. Context clues that might be relevant

Be thorough but focused on what's relevant to the question."""

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

        return call_openrouter(messages, model=self.model, temperature=self.temperature)

    def _reason_and_answer(
        self,
        question: str,
        choices: list[str],
        image_description: str,
        text_context: str
    ) -> tuple[str, int]:
        """Reason over all available information to produce an answer."""
        choice_str = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

        prompt = f"""Based on the following information, answer the multiple choice question.

Question: {question}

Image Analysis:
{image_description}

{f'Background Information: {text_context}' if text_context else ''}

Choices:
{choice_str}

Instructions:
1. Consider all the information provided (image analysis and background text).
2. Think through each choice systematically.
3. Determine which choice best answers the question.

Provide your reasoning, then state your final answer as "Answer: X" where X is the letter."""

        messages = [{"role": "user", "content": prompt}]

        return call_openrouter(
            messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=2048
        )

    def predict(
        self,
        question: str,
        choices: list[str],
        image: Image.Image | None = None,
        text_context: str = ""
    ) -> tuple[int, str, int]:
        """
        Make a prediction using recursive multimodal reasoning.

        For questions with images: decompose into image analysis + reasoning
        For text-only questions: use structured reasoning over text context
        """
        total_tokens = 0
        full_response = ""

        if image is not None:
            # Step 1: Analyze image
            image_desc, tokens1 = self._describe_image(image, question)
            total_tokens += tokens1
            full_response += f"[Image Analysis]\n{image_desc}\n\n"

            # Step 2: Reason and answer
            reasoning, tokens2 = self._reason_and_answer(
                question, choices, image_desc, text_context
            )
            total_tokens += tokens2
            full_response += f"[Reasoning]\n{reasoning}"
        else:
            # For text-only, use structured CoT
            choice_str = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

            prompt = f"""Answer this question using the provided information.

Question: {question}

{f'Background Information: {text_context}' if text_context else ''}

Choices:
{choice_str}

Approach this systematically:
1. Identify what the question is asking
2. Extract relevant information from the background
3. Evaluate each choice
4. Select the best answer

State your final answer as "Answer: X" where X is the letter."""

            messages = [{"role": "user", "content": prompt}]
            reasoning, tokens = call_openrouter(
                messages,
                model=self.model,
                temperature=self.temperature,
                max_tokens=2048
            )
            total_tokens = tokens
            full_response = reasoning

        predicted = extract_answer(full_response, len(choices))
        return predicted, full_response, total_tokens


def prepare_test_data(dataset, n_per_type: int = 50) -> list[dict]:
    """
    Prepare stratified test data from ScienceQA.

    Creates balanced samples across:
    - Image-only questions
    - Text-only questions
    - Image + Text questions
    """
    test_data = dataset['test']

    image_only = []
    text_only = []
    both = []

    for i, ex in enumerate(test_data):
        has_image = ex['image'] is not None
        has_text = bool(ex.get('hint', '').strip() or ex.get('lecture', '').strip())

        item = {
            'id': i,
            'question': ex['question'],
            'choices': ex['choices'],
            'answer': ex['answer'],
            'image': ex['image'],
            'hint': ex.get('hint', ''),
            'lecture': ex.get('lecture', ''),
            'subject': ex.get('subject', 'unknown'),
            'has_image': has_image,
            'has_text': has_text
        }

        if has_image and has_text:
            both.append(item)
        elif has_image:
            image_only.append(item)
        elif has_text:
            text_only.append(item)

    # Sample from each category
    random.shuffle(image_only)
    random.shuffle(text_only)
    random.shuffle(both)

    selected = []
    selected.extend(image_only[:n_per_type])
    selected.extend(text_only[:n_per_type])
    selected.extend(both[:n_per_type])

    print(f"Selected test data:")
    print(f"  Image-only: {len(image_only[:n_per_type])}")
    print(f"  Text-only: {len(text_only[:n_per_type])}")
    print(f"  Both: {len(both[:n_per_type])}")
    print(f"  Total: {len(selected)}")

    return selected


def run_experiment(
    test_data: list[dict],
    methods: list,
    results_dir: str = "results"
) -> pd.DataFrame:
    """
    Run the main experiment comparing all methods on the test data.
    """
    os.makedirs(results_dir, exist_ok=True)

    all_results = []

    for method in methods:
        print(f"\n{'='*60}")
        print(f"Running method: {method.name}")
        print(f"{'='*60}")

        method_results = []

        for item in tqdm(test_data, desc=method.name):
            # Prepare text context
            text_context = ""
            if item['lecture']:
                text_context += f"Lecture: {item['lecture']}\n"
            if item['hint']:
                text_context += f"Hint: {item['hint']}"
            text_context = text_context.strip()

            # Make prediction
            start_time = time.time()
            try:
                predicted, response, tokens = method.predict(
                    question=item['question'],
                    choices=item['choices'],
                    image=item['image'],
                    text_context=text_context
                )
                error = ""
            except Exception as e:
                predicted = 0
                response = ""
                tokens = 0
                error = str(e)

            latency_ms = (time.time() - start_time) * 1000

            is_correct = predicted == item['answer']

            result = ExperimentResult(
                question_id=item['id'],
                question=item['question'],
                choices=item['choices'],
                correct_answer=item['answer'],
                predicted_answer=predicted,
                method=method.name,
                is_correct=is_correct,
                has_image=item['has_image'],
                has_text_context=item['has_text'],
                subject=item['subject'],
                response_text=response[:500] if response else "",  # Truncate for storage
                latency_ms=latency_ms,
                tokens_used=tokens,
                error=error
            )

            method_results.append(result)
            all_results.append(result)

            # Small delay to avoid rate limits
            time.sleep(0.5)

        # Save intermediate results
        method_df = pd.DataFrame([asdict(r) for r in method_results])
        method_df.to_csv(f"{results_dir}/{method.name}_results.csv", index=False)

        # Print summary
        accuracy = sum(r.is_correct for r in method_results) / len(method_results)
        print(f"\n{method.name} Accuracy: {accuracy:.2%}")

    # Create combined dataframe
    results_df = pd.DataFrame([asdict(r) for r in all_results])
    results_df.to_csv(f"{results_dir}/all_results.csv", index=False)

    return results_df


def analyze_results(results_df: pd.DataFrame, results_dir: str = "results"):
    """
    Analyze experimental results and generate statistics.
    """
    import matplotlib.pyplot as plt
    from scipy import stats

    # Overall accuracy by method
    print("\n" + "="*60)
    print("OVERALL ACCURACY BY METHOD")
    print("="*60)

    method_accuracy = results_df.groupby('method')['is_correct'].agg(['mean', 'sum', 'count'])
    method_accuracy.columns = ['accuracy', 'correct', 'total']
    method_accuracy['accuracy_pct'] = method_accuracy['accuracy'] * 100
    print(method_accuracy)

    # Accuracy by question type
    print("\n" + "="*60)
    print("ACCURACY BY QUESTION TYPE")
    print("="*60)

    # Create question type column
    def get_q_type(row):
        if row['has_image'] and row['has_text_context']:
            return 'Both'
        elif row['has_image']:
            return 'Image-only'
        else:
            return 'Text-only'

    results_df['question_type'] = results_df.apply(get_q_type, axis=1)

    type_accuracy = results_df.pivot_table(
        values='is_correct',
        index='method',
        columns='question_type',
        aggfunc='mean'
    )
    print(type_accuracy)

    # Statistical tests
    print("\n" + "="*60)
    print("STATISTICAL COMPARISONS")
    print("="*60)

    methods = results_df['method'].unique()
    if len(methods) >= 2:
        # McNemar's test for paired comparison
        for i, m1 in enumerate(methods):
            for m2 in methods[i+1:]:
                df1 = results_df[results_df['method'] == m1].set_index('question_id')
                df2 = results_df[results_df['method'] == m2].set_index('question_id')

                common_ids = df1.index.intersection(df2.index)

                # Create contingency table
                both_correct = sum((df1.loc[common_ids, 'is_correct']) & (df2.loc[common_ids, 'is_correct']))
                m1_only = sum((df1.loc[common_ids, 'is_correct']) & ~(df2.loc[common_ids, 'is_correct']))
                m2_only = sum(~(df1.loc[common_ids, 'is_correct']) & (df2.loc[common_ids, 'is_correct']))
                neither = sum(~(df1.loc[common_ids, 'is_correct']) & ~(df2.loc[common_ids, 'is_correct']))

                # McNemar's test (comparing disagreements)
                n = m1_only + m2_only
                if n > 0:
                    # Using binomial test as approximation
                    p_value = stats.binom_test(m1_only, n, 0.5, alternative='two-sided') if hasattr(stats, 'binom_test') else 2 * min(
                        stats.binom.cdf(min(m1_only, m2_only), n, 0.5),
                        1 - stats.binom.cdf(max(m1_only, m2_only) - 1, n, 0.5)
                    )
                else:
                    p_value = 1.0

                print(f"\n{m1} vs {m2}:")
                print(f"  Both correct: {both_correct}")
                print(f"  {m1} only correct: {m1_only}")
                print(f"  {m2} only correct: {m2_only}")
                print(f"  Neither correct: {neither}")
                print(f"  McNemar p-value: {p_value:.4f}")

    # Generate visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart of overall accuracy
    ax1 = axes[0]
    methods = method_accuracy.index.tolist()
    accuracies = method_accuracy['accuracy_pct'].tolist()
    bars = ax1.bar(methods, accuracies, color=['#2ecc71', '#3498db', '#e74c3c'])
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Overall Accuracy by Method')
    ax1.set_ylim(0, 100)
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom')

    # Grouped bar chart by question type
    ax2 = axes[1]
    x = np.arange(len(type_accuracy.columns))
    width = 0.25

    for i, (method, row) in enumerate(type_accuracy.iterrows()):
        offset = (i - len(type_accuracy) / 2 + 0.5) * width
        ax2.bar(x + offset, row.values * 100, width, label=method)

    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy by Question Type')
    ax2.set_xticks(x)
    ax2.set_xticklabels(type_accuracy.columns)
    ax2.legend()
    ax2.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/accuracy_comparison.png", dpi=150)
    plt.close()

    # Save summary statistics
    summary = {
        'overall_accuracy': method_accuracy.to_dict(),
        'accuracy_by_type': type_accuracy.to_dict(),
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(results_df) // len(methods)
    }

    with open(f"{results_dir}/summary_stats.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {results_dir}/")

    return summary


def main():
    """Main experiment runner."""
    print("="*60)
    print("Visual-RLM Experiment")
    print("="*60)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Random seed: {SEED}")

    # Load dataset
    print("\nLoading ScienceQA dataset...")
    dataset = load_from_disk("/data/hypogenicai/workspaces/recursion-visual-text-claude/datasets/scienceqa")

    # Prepare test data
    print("\nPreparing stratified test data...")
    test_data = prepare_test_data(dataset, n_per_type=50)

    # Initialize methods
    print("\nInitializing methods...")
    methods = [
        BaselineDirectLVLM(),
        BaselineLVLMCoT(),
        VisualRLMLite(),
    ]

    # Run experiment
    results_dir = "/data/hypogenicai/workspaces/recursion-visual-text-claude/results"
    print(f"\nRunning experiment (results will be saved to {results_dir})...")
    results_df = run_experiment(test_data, methods, results_dir)

    # Analyze results
    print("\nAnalyzing results...")
    summary = analyze_results(results_df, results_dir)

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)

    return results_df, summary


if __name__ == "__main__":
    main()
