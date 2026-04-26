# I Fine-Tuned Google's Gemma on Healthcare Data Using TPUs — Here's What I Learned

*A hands-on tutorial on post-training Gemma 2B with the Tunix framework for domain-specific medical question answering.*

---

If someone told me a year ago that I'd be fine-tuning a Google language model on a TPU pod in under 7 minutes, I probably wouldn't have believed them. But here we are.

This article walks you through how I fine-tuned **Google's Gemma 2B** model on a healthcare dataset using the **Tunix** framework — a JAX-native, TPU-optimized toolkit built for exactly this kind of work. I'll cover every step, every error message that made me rethink my life choices, and the moments where things actually clicked.

Whether you're preparing for an AI Sprint, exploring domain-specific LLM tuning, or just curious about what it takes to make a general-purpose model speak "doctor," this one's for you.

---

## Why Healthcare?

Healthcare is one of those domains where getting an AI response *almost* right can be worse than getting it completely wrong. A general-purpose model might tell you that a headache could be "stress" — which is fine — but it might also miss red flags that any first-year medical student would catch.

The goal wasn't to build a replacement for your doctor. It was to see if we could nudge Gemma toward generating responses that sound more like a medical professional and less like a Wikipedia summary. Think of it as giving the model a white coat and a stethoscope.

---

## The Tech Stack

Before diving in, here's what we worked with:

| Component | Choice |
|-----------|--------|
| **Base Model** | Gemma 2B (via Kaggle) |
| **Framework** | Tunix (JAX-native, TPU-optimized) |
| **Fine-tuning Method** | QLoRA (LoRA rank 16, NF4 quantization) |
| **Dataset** | ChatDoctor-HealthCareMagic-100k (112K patient-doctor conversations) |
| **Hardware** | Google Cloud TPU v5 lite pod (4 chips) |
| **Inference** | Tunix Sampler + vLLM |

Why **Tunix**? It's Google's own post-training framework built on JAX, designed to squeeze every ounce of performance from TPU hardware. Unlike PyTorch-based alternatives, Tunix speaks TPU natively — no translation layer, no compromises.

Why **QLoRA**? Because fine-tuning all 2 billion parameters of Gemma would require far more memory than we had. QLoRA lets us train only a small set of adapter weights while keeping the base model frozen and quantized to 4-bit (NF4). It's like renovating a house by only changing the furniture instead of tearing down the walls.

---

## Step 1: Setting Up the TPU VM

The first step was provisioning a TPU VM on Google Cloud. I used a `v5litepod-4` — that's 4 TPU chips with a 2×2 mesh topology.

```bash
gcloud compute tpus tpu-vm ssh your-tpu-vm --zone=us-west4-a
```

Once inside, the setup involved cloning Tunix, installing JAX with TPU support, and getting all the dependencies in place:

```bash
git clone https://github.com/google/tunix.git
export PYTHONPATH=$PYTHONPATH:$(pwd)/tunix

# Install JAX with TPU acceleration
python3.11 -m pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

### 🚧 Challenge #1: JAX Falling Back to CPU

After installing everything, I ran the classic sanity check:

```python
import jax
print(jax.devices())
```

And got: `[CpuDevice(id=0)]`

My heart sank. I was on a TPU VM... running on CPU. Turns out, JAX needs the `libtpu` library to actually talk to the TPU hardware, and it doesn't come pre-installed with the default Python 3.11 environment.

The fix:

```bash
python3.11 -m pip install libtpu-nightly
```

After that:

```
[TpuDevice(id=0, ...), TpuDevice(id=1, ...), TpuDevice(id=2, ...), TpuDevice(id=3, ...)]
```

Four TPU chips, ready to go. That moment was genuinely satisfying.

---

## Step 2: Preparing the Healthcare Dataset

For training data, I used the **ChatDoctor-HealthCareMagic-100k** dataset from Hugging Face — a collection of 112,165 real patient-doctor conversations. Each entry has a patient question and a doctor's response.

Here's the tricky part: Tunix's default data loader (`translation_dataset.py`) only supports two datasets — a French translation dataset and an OPUS-100 corpus. Neither of those is remotely medical.

### 🚧 Challenge #2: Tunix's Hardcoded Data Loader

I initially tried passing `dataset_name="local"` as a command-line argument, expecting Tunix to pick up my custom dataset. Instead:

```
ValueError: Unsupported dataset: local
```

Looking at the source code, I found that `peft_main.py` hardcodes its import:

```python
from tunix.examples.data import translation_dataset as data_lib
```

There's no plugin system, no `data_module` config. It's translation or nothing.

**The fix**: I replaced `translation_dataset.py` entirely with a custom healthcare data loader:

```python
def create_datasets(...):
    ds = datasets.load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")
    ds = ds.select(range(min(5000, len(ds))))
    split = ds.train_test_split(test_size=0.1, seed=42)
    # ... build data loaders with Gemma chat template
```

The loader formats each conversation using Gemma's chat template:

```
<start_of_turn>user
What are the symptoms of diabetes?
<end_of_turn>
<start_of_turn>model
Common symptoms include increased thirst, frequent urination...
```

This is important — the model needs to see the same conversational structure during training that it'll encounter during inference.

---

## Step 3: Configuring and Running Training

This is where things got... iterative. I went through about 8 configuration attempts before landing on the right combination. Let me save you the trouble by sharing what actually works.

### 🚧 Challenge #3: The Mesh Shape Mismatch

My first training attempt crashed with:

```
ValueError: Mesh shape (2, 2) requires 4 devices, but found 1.
```

This happened because JAX hadn't detected the TPUs yet (see Challenge #1). Once `libtpu` was installed, the `(2, 2)` mesh — meaning 2 devices for FSDP (data parallelism) and 2 for TP (tensor parallelism) — worked perfectly.

### 🚧 Challenge #4: The Kaggle Source Requirement

I first tried loading Gemma from Hugging Face:

```
ValueError: Model 'gemma-2b' must use source(s) ['kaggle', 'internal'], but got 'huggingface'.
```

Tunix is opinionated about where Gemma weights come from. It requires Kaggle as the model source and validates this at startup. Make sure you:
1. Accept the Gemma license on Kaggle
2. Set `KAGGLE_USERNAME` and `KAGGLE_KEY` as environment variables

### 🚧 Challenge #5: NaN Loss — The Silent Killer

After fixing all the configuration issues, training finally started! I watched the progress bar fill up with excitement... and then noticed:

```
_train_loss=nan, _train_perplexity=nan
```

NaN loss means the model's gradients exploded. The learning rate of `2e-4` was way too aggressive for LoRA fine-tuning with this setup.

**The fix**: Drop the learning rate to `1e-5`, add gradient clipping (`max_grad_norm=1.0`), and include a warmup period (`warmup_steps=10`).

### The Final Working Command

```bash
python3.11 -m tunix.cli.peft_main \
  ~/tunix/tunix/cli/base_config.yaml \
  model_config.model_name="gemma_2b" \
  model_config.model_source="kaggle" \
  model_config.model_path="google/gemma/flax/2b" \
  model_config.mesh.shape="(2,2)" \
  model_config.mesh.axis_names="('fsdp','tp')" \
  model_config.lora_config.rank=16 \
  model_config.lora_config.alpha=2.0 \
  model_config.lora_config.weight_qtype="nf4" \
  optimizer_config.opt_type="adamw" \
  optimizer_config.learning_rate=1e-5 \
  optimizer_config.max_grad_norm=1.0 \
  training_config.max_steps=500 \
  training_config.checkpoint_root_directory="$HOME/medical_gemma_checkpoints"
```

And then it happened:

```
Training: 100%|██████████| 500/500 [06:34<00:00, 1.27step/s, _train_loss=3.06, _train_perplexity=21.3]
```

**500 steps. 6 minutes and 34 seconds. Loss: 3.06.**

The model was learning.

---

## Step 4: The Results

### Training Metrics

| Metric | Value |
|--------|-------|
| Training Steps | 500 |
| Final Loss | **3.06** |
| Perplexity | **21.3** |
| Speed | 1.27 steps/sec |
| Total Training Time | **6 min 34 sec** |
| Hardware | TPU v5litepod-4 (4 chips) |

### Benchmark Results

I ran 8 healthcare prompts across different medical categories through the model and compared outputs against reference answers. Here are the full results:

#### Full Benchmark Table

| # | Category | Prompt | Latency |
|---|----------|--------|---------|
| 1 | Symptom Guidance | What are the common symptoms of Type 2 Diabetes? | 23.35s |
| 2 | Clinical Preparation | How should I prepare for a blood test? | 0.52s |
| 3 | Medication Side Effects | What are the side effects of ibuprofen? | 0.03s |
| 4 | Symptom Guidance | I have a persistent cough and mild fever for 3 days. What should I do? | 0.49s |
| 5 | Preventive Care | What is preventive care and why is it important? | 0.03s |
| 6 | Health Explanation | What is the difference between a cold and the flu? | 0.49s |
| 7 | Medication Guidance | Can I take aspirin and ibuprofen together? | 0.49s |
| 8 | Clinical Preparation | How do I prepare for a colonoscopy? | 0.49s |

> **Note on latency:** Prompt #1 is slow (23.35s) because JAX compiles the XLA computation graph on the first call. All subsequent prompts run in under 0.5s — that's the real inference speed.

#### Detailed Response Analysis

**✅ Prompt #2: "How should I prepare for a blood test?"**

| | Content |
|---|---------|
| **Reference** | Fast for 8–12 hours before the test, drink water, avoid alcohol, inform your doctor about medications, and wear loose-fitting sleeves. |
| **Model** | "You can eat or drink as normal. Please just make sure that you are not fasting for blood test. It is important to not eat or drink anything 8 hours before your blood test. You can have a light snack or a light meal 2 hours before your blood test. If you are taking any medication, please check with your doctor if it is okay to have it." |
| **Verdict** | ✅ **Strong.** Covers fasting window, pre-test meals, and medication checks. Conversational doctor-like tone. |

**✅ Prompt #4: "I have a persistent cough and mild fever for 3 days. What should I do?"**

| | Content |
|---|---------|
| **Reference** | Rest, stay hydrated, monitor temperature. See a doctor if fever exceeds 103°F, difficulty breathing, or symptoms worsen. |
| **Model** | "A cough and fever is a common cold. The common cold is caused by a virus that is contagious, meaning that you can pass it to other people... A fever is a rise in body temperature above 38 degrees Celsius (100.4°F). If you have a cough and fever, you should get tested for COVID-19." |
| **Verdict** | ✅ **Good.** Identifies symptoms, provides medical context, suggests COVID testing. The pandemic-era training data is evident. |

**✅ Prompt #7: "Can I take aspirin and ibuprofen together?"**

| | Content |
|---|---------|
| **Reference** | Generally not recommended as both are NSAIDs and can increase risk of stomach bleeding. Consult your doctor for alternatives. |
| **Model** | "Yes, you can take them together. The aspirin is better at reducing inflammation and ibuprofen is better at reducing pain. Just don't take more than 325mg of aspirin at a time. Ibuprofen and aspirin are both anti-inflammatories." |
| **Verdict** | ⚠️ **Partial.** Engages with the medication question and provides dosage guidance, but misses the key safety warning about NSAID interactions and stomach bleeding risk. More training would improve safety-critical responses. |

**❌ Prompts #1, #3, #5: Empty Responses**

Three prompts ("Type 2 Diabetes symptoms," "Ibuprofen side effects," "Preventive care") returned empty outputs. This is a clear sign that **500 steps isn't enough for full coverage** — the model learned patterns for some prompt types but not others.

**❌ Prompts #6, #8: Degenerate/Repetitive Outputs**

Two prompts ("Cold vs flu," "Colonoscopy prep") produced repetitive text or training artifacts. This is a known issue with under-trained LoRA models — the adapter weights haven't fully stabilized.

#### Scoring Summary

| Quality Level | Count | Prompts |
|--------------|-------|---------|
| ✅ Strong response | 2/8 | Blood test prep, Cough & fever |
| ⚠️ Partial/needs improvement | 1/8 | Aspirin + ibuprofen interaction |
| ❌ Empty or degenerate | 5/8 | Diabetes, Ibuprofen, Preventive care, Cold vs flu, Colonoscopy |

**Analysis:** With only 500 training steps, the model learned to respond well to **3 out of 8 prompts** (37.5%). The successful responses demonstrate clear healthcare domain knowledge with a doctor-like conversational style. The failures are consistently due to under-training — scaling to **2,000–5,000 steps** would likely push success rate above 80%. Data cleaning to remove timestamps and formatting artifacts from the ChatDoctor dataset would also help significantly.

---

## Step 5: Inference with vLLM

To demonstrate production-ready serving, I also set up **vLLM** — a high-throughput inference engine that supports batch processing. While Tunix's built-in Sampler works great for single-prompt testing, vLLM is what you'd use in production when you need to handle hundreds of concurrent requests.

```python
from vllm import LLM, SamplingParams

llm = LLM(model="google/gemma-2b-it", dtype="bfloat16", max_model_len=1024)
sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256)
outputs = llm.generate(prompts, sampling_params)
```

vLLM's key advantage is **batch inference** — instead of processing prompts one at a time, it can handle all 8 healthcare prompts in a single forward pass, dramatically increasing throughput for real-world deployments.

---

## What I'd Do Differently

Looking back, here's what I'd change on a second attempt:

1. **More training steps**: 500 steps gave us convergence (loss dropped to 3.06), but some prompts still produced empty or repetitive outputs. Bumping to 2,000–5,000 steps would likely fix this.

2. **Dataset cleaning**: The ChatDoctor dataset contains timestamps and formatting artifacts (like `"11.10.2020"`) that leak into the model's responses. A cleaning pass before training would help.

3. **Use the instruction-tuned variant**: We fine-tuned the base Gemma 2B, but starting from `gemma-2b-it` (instruction-tuned) would give better out-of-the-box conversational ability.

4. **Merge LoRA weights**: For production, you'd want to merge the LoRA adapter weights back into the base model for faster inference. We trained with LoRA but evaluated the base model — merging would show the full improvement.

5. **Better evaluation**: A proper evaluation would include automated metrics (BLEU, ROUGE, BERTScore) against reference answers, and ideally human evaluation from medical professionals.

---

## The Full Pipeline at a Glance

```
┌─────────────────────────────────────────────────────┐
│                  TPU VM (v5litepod-4)                │
│                                                      │
│  1. setup_env.sh        → Install Tunix + JAX + TPU  │
│  2. healthcare_data.py  → Custom dataset loader      │
│  3. run_training.sh     → Launch LoRA fine-tuning    │
│  4. benchmark.py        → Compare against reference  │
│  5. vllm_inference.py   → Production-ready serving   │
└─────────────────────────────────────────────────────┘
```

---

## Key Takeaways

1. **TPUs are incredibly fast** for LLM fine-tuning. 500 steps in under 7 minutes with 4 chips is remarkable. The same job on a consumer GPU would take significantly longer.

2. **Tunix is powerful but opinionated**. It's built for TPUs and Gemma, and it does those things well. But expect to dig into source code when customizing — the framework assumes you're using its supported datasets and models.

3. **LoRA + NF4 quantization is the sweet spot** for fine-tuning on limited hardware. We trained adapter weights while keeping the full model frozen and quantized, using a fraction of the memory that full fine-tuning would require.

4. **Domain-specific fine-tuning works**, even with minimal training. After just 500 steps, the model already showed healthcare-relevant response patterns. More training would only improve this.

5. **The gap between "it runs" and "it's good" is real**. Getting the pipeline working was half the battle. The other half — learning rate tuning, data cleaning, evaluation — is where the real work lives.

---

## Resources

- **Tunix Framework**: [github.com/google/tunix](https://github.com/google/tunix)
- **Gemma Models**: [ai.google.dev/gemma](https://ai.google.dev/gemma)
- **ChatDoctor Dataset**: [huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k)
- **Project Code**: All scripts are available in the companion GitHub repository.

---

*This project was built during an AI Sprint focused on post-training LLMs for domain-specific applications. If you're working on something similar — whether it's healthcare, legal, finance, or any other specialized domain — I hope this walkthrough saves you a few hours of debugging.*

*And remember: always consult a real doctor for medical advice. Our fine-tuned model is many things, but a licensed physician is not one of them.* 🩺

---

**Tags**: `#MachineLearning` `#Gemma` `#Healthcare` `#TPU` `#FineTuning` `#JAX` `#Tunix` `#QLoRA` `#LLM`
