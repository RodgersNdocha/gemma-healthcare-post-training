"""Healthcare dataset loader for Tunix PEFT training.

This module replaces Tunix's default translation_dataset.py to load
medical conversation data from HuggingFace for Gemma fine-tuning.

Dataset: lavita/ChatDoctor-HealthCareMagic-100k
Format: Patient/Doctor conversation pairs mapped to Gemma chat template.
"""
from collections.abc import Iterable
from typing import Any
import datasets
from grain import python as grain
import numpy as np
from tunix.generate import tokenizer_adapter as tokenizer_lib
from tunix.sft.peft_trainer import TrainingInput

INPUT_TEMPLATE = {
    "prefix": "<start_of_turn>user\n",
    "suffix": "\n<end_of_turn>\n<start_of_turn>model\n",
}


def create_datasets(
    dataset_name,
    global_batch_size,
    max_target_length,
    num_train_epochs,
    tokenizer,
    instruct_tuned=False,
    tfds_download=True,
    input_template=None,
):
    """Creates train and eval data iterators from ChatDoctor-HealthCareMagic-100k."""
    ds = datasets.load_dataset(
        "lavita/ChatDoctor-HealthCareMagic-100k", split="train"
    )
    ds = ds.select(range(min(5000, len(ds))))
    split = ds.train_test_split(test_size=0.1, seed=42)
    train_ds, eval_ds = split["train"], split["test"]

    input_template = INPUT_TEMPLATE
    train_loader = _build_data_loader(
        data_source=train_ds,
        batch_size=global_batch_size,
        num_epochs=num_train_epochs,
        max_seq_len=max_target_length,
        tokenizer=tokenizer,
        input_template=input_template,
    )
    eval_loader = _build_data_loader(
        data_source=eval_ds,
        batch_size=global_batch_size,
        num_epochs=1,
        max_seq_len=max_target_length,
        tokenizer=tokenizer,
        input_template=input_template,
    )
    return train_loader, eval_loader


def _build_data_loader(
    *, data_source, batch_size, num_epochs, max_seq_len, tokenizer, input_template
):
    """Builds a Grain DataLoader for the given data source."""
    return grain.DataLoader(
        data_source=data_source,
        sampler=grain.IndexSampler(
            num_records=len(data_source),
            num_epochs=num_epochs,
            shard_options=grain.NoSharding(),
        ),
        operations=[
            _Tokenize(tokenizer, input_template),
            _BuildTrainInput(max_seq_len, tokenizer.pad_id()),
            _FilterOverlength(max_seq_len),
            grain.Batch(batch_size=batch_size, drop_remainder=True),
        ],
    )


class _Tokenize(grain.MapTransform):
    """Tokenize patient/doctor pairs into source and target tokens."""

    def __init__(self, tokenizer, input_template):
        self._tokenizer = tokenizer
        self._input_template = input_template

    def map(self, element):
        patient = element.get("input", element.get("instruction", ""))
        doctor = element.get("output", element.get("response", ""))
        src_tokens = self._tokenizer.tokenize(
            patient,
            prefix=self._input_template["prefix"],
            suffix=self._input_template["suffix"],
            add_eos=False,
        )
        dst_tokens = self._tokenizer.tokenize(doctor, add_eos=True)
        return src_tokens, dst_tokens


class _BuildTrainInput(grain.MapTransform):
    """Build a TrainingInput from source and destination tokens."""

    def __init__(self, max_seq_len, pad_value):
        self._max_seq_len = max_seq_len
        self._pad_value = pad_value

    def map(self, tokens):
        src_tokens, dst_tokens = tokens
        tokens = np.concat([src_tokens, dst_tokens], axis=0)
        q_mask = np.zeros_like(src_tokens, dtype=np.bool)
        a_mask = np.ones_like(dst_tokens, dtype=np.bool)
        mask = np.concat([q_mask, a_mask], axis=0)
        tokens = self._pad_up_to_max_len(tokens, self._pad_value)
        mask = self._pad_up_to_max_len(mask, 0)
        return TrainingInput(input_tokens=tokens, input_mask=mask)

    def _pad_up_to_max_len(self, input_tensor, pad_value):
        seq_len = input_tensor.shape[0]
        to_pad = np.maximum(self._max_seq_len - seq_len, 0)
        return np.pad(
            input_tensor, [[0, to_pad]], mode="constant", constant_values=pad_value
        )


class _FilterOverlength(grain.FilterTransform):
    """Filter out examples that exceed max sequence length."""

    def __init__(self, max_seq_len):
        self._max_seq_len = max_seq_len

    def filter(self, element):
        return element.input_tokens.shape[0] <= self._max_seq_len
