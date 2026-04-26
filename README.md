# Gemma Healthcare Post-Training

Fine-tuning Google's **Gemma 2B** model on a curated healthcare instruction dataset using the **Tunix** framework on Google Cloud TPUs.

## Project Overview

This project demonstrates post-training Gemma on medical conversation data containing patient questions, health explanations, symptom guidance, preventive care information, and clinical preparation advice. The model was fine-tuned using QLoRA (Quantized Low-Rank Adaptation) for memory-efficient training on a TPU v5 lite pod.

## Training Results

| Metric | Value |
|--------|-------|
| Training Steps | 500 |
| Final Loss | **3.06** |
| Perplexity | **21.3** |
| Speed | 1.27 steps/sec |
| Total Time | 6 min 34 sec |
| TPU | v5litepod-4 (4 chips) |

## Tech Stack

- **Model**: Gemma 2B (via Kaggle)
- **Framework**: [Tunix](https://github.com/google/tunix) (JAX-native, TPU-optimized)
- **Dataset**: [ChatDoctor-HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k) (112,165 patient-doctor conversations)
- **Fine-tuning**: LoRA (rank=16, alpha=2.0, NF4 quantization)
- **Hardware**: Google Cloud TPU v5 lite pod (4 chips, mesh 2×2)

## Project Structure

```
├── setup_env.sh          # TPU VM environment setup
├── healthcare_data.py    # Custom dataset loader (replaces Tunix default)
├── prepare_data.py       # Dataset download and formatting
├── train_config.yaml     # Training hyperparameters
├── run_training.sh       # Training launch script
├── test_medical.py       # Inference test script
└── evaluate_model.py     # Evaluation with MedQA benchmarks
```

## Quick Start

### Prerequisites
- Google Cloud TPU VM (v5 lite or newer)
- Kaggle account with Gemma license accepted
- Python 3.11+

### Setup & Training
```bash
# 1. SSH into TPU VM
gcloud compute tpus tpu-vm ssh YOUR_TPU_VM --zone=YOUR_ZONE

# 2. Set credentials
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_key"

# 3. Run setup
bash setup_env.sh

# 4. Copy dataset loader into Tunix
cp healthcare_data.py tunix/tunix/examples/data/translation_dataset.py

# 5. Launch training
bash run_training.sh

# 6. Test inference
python3.11 test_medical.py
```

## Sample Output

**Q: How should I prepare for a blood test?**
> You can eat or drink as normal. Please just make sure that you are not fasting for blood test. It is important to not eat or drink anything 8 hours before your blood test. You can have a light snack or a light meal 2 hours before your blood test. If you are taking any medication, please check with your doctor if it is okay to have it.

## License

This project uses Google's Gemma model under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
