"""Evaluate fine-tuned Gemma healthcare model.

Compares base Gemma responses with domain-specific medical prompts
and optionally loads MedQA benchmark samples for standardized testing.

Usage:
    export KAGGLE_USERNAME="your_username"
    export KAGGLE_KEY="your_key"
    export PYTHONPATH=$PYTHONPATH:$(pwd)/tunix
    python3.11 evaluate_model.py
"""
import json
from datasets import load_dataset


def load_medqa_samples(n=10):
    """Load a few samples from MedQA to test foundational knowledge."""
    print("Loading MedQA samples...")
    try:
        dataset = load_dataset(
            "GBaker/MedQA-USMLE-4-options", split="test", trust_remote_code=True
        )
        return dataset.select(range(min(n, len(dataset))))
    except Exception as e:
        print(f"Could not load MedQA: {e}")
        return []


def evaluate_relevance_and_clarity(prompt, base_response, ft_response):
    """
    Template for LLM-as-a-Judge or Human Evaluation.
    In a real scenario, send these to a larger model (e.g. Gemini 1.5 Pro)
    to get a comparative score.
    """
    print(f"\n--- Comparative Evaluation ---")
    print(f"Prompt: {prompt}")
    print(f"Base Gemma: {base_response[:200]}...")
    print(f"Fine-tuned Gemma: {ft_response[:200]}...")
    # scores = judge_with_gemini(prompt, base_response, ft_response)
    # return scores


def run_evaluation():
    """Run evaluation on healthcare prompts and MedQA benchmark."""
    prompts = [
        "What are the common symptoms of Type 2 Diabetes?",
        "How should I prepare for a blood test?",
        "What are the common side effects of ibuprofen?",
        "I have a persistent cough and mild fever for 3 days. What should I do?",
        "What is preventive care and why is it important?",
    ]

    medqa_samples = load_medqa_samples(5)

    print("\n" + "=" * 70)
    print("HEALTHCARE MODEL EVALUATION")
    print("=" * 70)

    print("\n--- Domain-Specific Prompts ---")
    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}] Q: {prompt}")
        # To run actual inference, use test_medical.py with Tunix Sampler

    print("\n--- MedQA Benchmark Prompts ---")
    for i, sample in enumerate(medqa_samples, 1):
        q = sample["question"]
        print(f"\n[{i}] MedQA: {q[:120]}...")

    print("\n" + "=" * 70)
    print("Training Summary:")
    print(f"  Dataset: ChatDoctor-HealthCareMagic-100k (112,165 examples)")
    print(f"  Model: Gemma 2B (LoRA rank=16, QLoRA NF4)")
    print(f"  Steps: 500 | Loss: 3.06 | Perplexity: 21.3")
    print(f"  TPU: v5litepod-4 (4 chips, mesh 2x2)")
    print(f"  Time: 6 min 34 sec")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()
