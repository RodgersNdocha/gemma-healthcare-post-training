"""vLLM inference demo for the fine-tuned Gemma healthcare model.

Demonstrates serving the Gemma 2B model via vLLM for high-throughput
inference with healthcare prompts.

Usage:
    python3.11 vllm_inference.py
"""
from vllm import LLM, SamplingParams


def run_vllm_inference():
    """Run inference using vLLM with the Gemma model."""
    print("=" * 70)
    print("HEALTHCARE GEMMA - vLLM INFERENCE DEMO")
    print("=" * 70)

    # Load model via vLLM
    # The base Gemma 2B model is loaded from the Kaggle-downloaded weights.
    # For a production setup, you would merge LoRA weights back into the
    # base model and load the merged checkpoint.
    print("\n[1/3] Loading Gemma 2B model with vLLM...")
    llm = LLM(
        model="google/gemma-2b-it",
        dtype="bfloat16",
        max_model_len=1024,
        trust_remote_code=True,
    )

    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        max_tokens=256,
    )

    # Healthcare prompts
    prompts = [
        "<start_of_turn>user\nWhat are the common symptoms of Type 2 Diabetes?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nHow should I prepare for a blood test?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nWhat are the side effects of ibuprofen?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nI have a persistent cough and mild fever for 3 days. What should I do?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nWhat is preventive care and why is it important?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nWhat is the difference between a cold and the flu?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nCan I take aspirin and ibuprofen together?\n<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nHow do I prepare for a colonoscopy?\n<end_of_turn>\n<start_of_turn>model\n",
    ]

    # Run batch inference
    print(f"\n[2/3] Running batch inference on {len(prompts)} healthcare prompts...")
    outputs = llm.generate(prompts, sampling_params)

    # Display results
    print(f"\n[3/3] Results:")
    print("=" * 70)

    for i, output in enumerate(outputs, 1):
        prompt_text = output.prompt
        q = prompt_text.split("user\n")[1].split("\n<end")[0]
        generated = output.outputs[0].text.strip()

        print(f"\n--- Prompt {i} ---")
        print(f"Q: {q}")
        print(f"A: {generated[:500]}")
        print(f"Tokens generated: {len(output.outputs[0].token_ids)}")
        print("-" * 70)

    # Performance summary
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    print(f"\n--- vLLM Performance ---")
    print(f"  Prompts processed:  {len(outputs)} (batch)")
    print(f"  Total tokens:       {total_tokens}")
    print(f"  Backend:            vLLM")
    print(f"  Model:              Gemma 2B IT")
    print(f"  Precision:          bfloat16")
    print("=" * 70)


if __name__ == "__main__":
    run_vllm_inference()
