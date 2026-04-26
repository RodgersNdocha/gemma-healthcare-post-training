"""Test fine-tuned Gemma healthcare model.

Loads the base Gemma 2B model via Tunix and runs inference
with healthcare-specific prompts on TPU.

Usage:
    export KAGGLE_USERNAME="your_username"
    export KAGGLE_KEY="your_key"
    export PYTHONPATH=$PYTHONPATH:$(pwd)/tunix
    python3.11 test_medical.py
"""
import jax
from jax.experimental import mesh_utils
from tunix.generate import sampler as sampler_lib
from tunix.cli.utils import model as model_lib

print(f"TPU Devices: {jax.devices()}")

# Create mesh — (2,2) for 4 TPU chips
mesh = jax.sharding.Mesh(
    mesh_utils.create_device_mesh((2, 2)),
    axis_names=("fsdp", "tp"),
)

# Model config — no LoRA for inference (base model)
model_config = {
    "model_name": "gemma_2b",
    "model_source": "kaggle",
    "model_id": "gemma_2b",
    "model_path": "google/gemma/flax/2b",
    "model_download_path": "/tmp/models",
    "rng_seed": 0,
    "model_display": False,
    "intermediate_ckpt_dir": "/tmp/intermediate_ckpt/",
    "use_flash_attention": False,
    "flash_attention_block_size": 1024,
    "lora_config": {},
    "mesh": {"shape": "(2,2)", "axis_names": "('fsdp','tp')"},
}

tokenizer_config = {
    "tokenizer_path": "/tmp/models/models/google/gemma/flax/2b/2/tokenizer.model",
    "tokenizer_type": "sentencepiece",
    "add_bos": True,
    "add_eos": True,
}

with mesh:
    # Load model and tokenizer
    model, tokenizer_path = model_lib.create_model(
        model_config, tokenizer_config, mesh
    )
    tokenizer = model_lib.create_tokenizer(tokenizer_config, tokenizer_path)

    # Create sampler using actual model config attributes
    cache_config = sampler_lib.CacheConfig(
        cache_size=1024,
        num_layers=model.config.num_layers,
        num_kv_heads=model.config.num_kv_heads,
        head_dim=model.config.head_dim,
    )
    sampler = sampler_lib.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=cache_config,
    )

    # Healthcare test prompts
    prompts = [
        "What are the common symptoms of Type 2 Diabetes?",
        "How should I prepare for a blood test?",
        "I have a persistent cough and mild fever for 3 days. What should I do?",
        "What is preventive care and why is it important?",
        "What are the side effects of ibuprofen?",
    ]

    print("=" * 70)
    print("HEALTHCARE GEMMA - MODEL EVALUATION")
    print("=" * 70)

    for i, prompt in enumerate(prompts, 1):
        formatted = (
            f"<start_of_turn>user\n{prompt}\n<end_of_turn>\n<start_of_turn>model\n"
        )
        result = sampler(
            input_strings=formatted,
            max_generation_steps=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
        )
        print(f"\n--- Prompt {i} ---")
        print(f"Q: {prompt}")
        print(f"A: {result.text[0]}")
        print("-" * 70)

    print("\nEvaluation complete!")
