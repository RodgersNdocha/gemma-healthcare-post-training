#!/bin/bash
# run_training.sh - Launch Gemma healthcare fine-tuning with Tunix
# Requires: setup_env.sh to have been run first
# Requires: KAGGLE_USERNAME and KAGGLE_KEY environment variables set
# Requires: healthcare_data.py copied to tunix/tunix/examples/data/translation_dataset.py

set -x

export PYTHONPATH=$PYTHONPATH:$(pwd)/tunix

# Copy healthcare dataset loader into Tunix
cp healthcare_data.py tunix/tunix/examples/data/translation_dataset.py

python3.11 -m tunix.cli.peft_main \
  ~/tunix/tunix/cli/base_config.yaml \
  model_config.model_name="gemma_2b" \
  model_config.model_id="gemma_2b" \
  model_config.model_path="google/gemma/flax/2b" \
  model_config.model_source="kaggle" \
  model_config.model_download_path="/tmp/models" \
  model_config.intermediate_ckpt_dir="/tmp/intermediate_ckpt/" \
  model_config.mesh.shape="(2,2)" \
  model_config.mesh.axis_names="('fsdp','tp')" \
  model_config.lora_config.rank=16 \
  model_config.lora_config.alpha=2.0 \
  model_config.lora_config.weight_qtype="nf4" \
  model_config.lora_config.tile_size=256 \
  model_config.lora_config.module_path=".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj" \
  tokenizer_config.tokenizer_path="/tmp/models/models/google/gemma/flax/2b/2/tokenizer.model" \
  tokenizer_config.tokenizer_type="sentencepiece" \
  dataset_name="medical" \
  batch_size=4 \
  max_target_length=512 \
  num_train_epochs=3 \
  optimizer_config.opt_type="adamw" \
  optimizer_config.learning_rate=1e-5 \
  optimizer_config.weight_decay=0.1 \
  optimizer_config.warmup_steps=10 \
  optimizer_config.max_grad_norm=1.0 \
  optimizer_config.b1=0.9 \
  optimizer_config.b2=0.99 \
  training_config.max_steps=500 \
  training_config.eval_every_n_steps=50 \
  training_config.checkpoint_root_directory="$HOME/medical_gemma_checkpoints" \
  training_config.data_sharding_axis="['fsdp']"
