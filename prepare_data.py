"""Prepare healthcare dataset for Tunix PEFT training.

Downloads the ChatDoctor-HealthCareMagic-100k dataset from HuggingFace
and formats it as instruction/output JSONL for reference.

Note: The actual data loading during training is handled by healthcare_data.py
which replaces Tunix's translation_dataset.py.
"""
import json
from datasets import load_dataset


def prepare_healthcare_data():
    """Download and format the healthcare dataset."""
    print("Loading dataset from Hugging Face...")
    dataset = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")

    print(f"Loaded {len(dataset)} examples. Formatting...")

    formatted_data = []

    for i, entry in enumerate(dataset):
        formatted_data.append(
            {
                "instruction": entry.get("input", entry.get("instruction", "")),
                "input": "",
                "output": entry.get("output", entry.get("response", "")),
            }
        )

        if i >= 5000:  # Limit to 5000 for faster experimentation
            break

    output_path = "healthcare_sft_data.jsonl"
    with open(output_path, "w") as f:
        for entry in formatted_data:
            f.write(json.dumps(entry) + "\n")

    print(f"Data preparation complete. Saved {len(formatted_data)} examples to {output_path}")


if __name__ == "__main__":
    prepare_healthcare_data()
