"""
Build (model, tokenizer) per model key, handle the three tokenizer families, and the
optional subword vocab extension.

- subword / char (mDeBERTa, mmBERT, CAMeLBERT, CANINE): `AutoModelForSequenceClassification`.
- byte (ByT5): no HF seq-classification head exists for T5, so we wrap `T5EncoderModel`
  with mean-pooling + a linear head (`ByT5ForSequenceClassification`), Trainer-compatible.
  It is a plain `nn.Module` whose encoder shares its embedding tensor, so checkpoints
  must be saved with `save_safetensors=False` (train.py does this for the byte family).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C


class ByT5ForSequenceClassification(nn.Module):
    """ByT5 encoder + masked mean-pool + linear classification head."""

    def __init__(self, hf_id: str, num_labels: int, id2label, label2id, dropout=0.1):
        super().__init__()
        from transformers import T5EncoderModel
        self.encoder = T5EncoderModel.from_pretrained(hf_id)
        hidden = self.encoder.config.d_model
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        # expose a HF-like config so Trainer / save_pretrained-style calls behave
        self.config = self.encoder.config
        self.config.num_labels = num_labels
        self.config.id2label = id2label
        self.config.label2id = label2id
        self.num_labels = num_labels

    # Trainer(gradient_checkpointing=True) calls these on the model it is given.
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.encoder.gradient_checkpointing_disable()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **_):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        logits = self.classifier(self.dropout(pooled))
        loss = None if labels is None else nn.CrossEntropyLoss()(logits, labels)
        from transformers.modeling_outputs import SequenceClassifierOutput
        return SequenceClassifierOutput(loss=loss, logits=logits)


def build(model_key: str, classes: list[str]):
    """Return (model, tokenizer). `classes` are the sorted class names for id↔label."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    spec = C.MODELS[model_key]
    hf_id, family = spec["hf"], spec["family"]
    id2label = {i: c for i, c in enumerate(classes)}
    label2id = {c: i for i, c in enumerate(classes)}

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if family == "byte":
        model = ByT5ForSequenceClassification(hf_id, len(classes), id2label, label2id)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, num_labels=len(classes), id2label=id2label, label2id=label2id)
    return model, tokenizer


def maybe_extend_vocab(model_key: str, model, tokenizer, train_texts: list[str]) -> int:
    """For subword models only: add frequent whitespace tokens the tokenizer would
    otherwise split into many pieces, as new vocab items (embeddings randomly init).
    Returns the number of tokens added. No-op for char/byte families or when disabled."""
    if not C.EXTEND_VOCAB or C.MODELS[model_key]["family"] != "subword":
        return 0
    cnt: Counter[str] = Counter()
    for t in train_texts:
        cnt.update(t.split())
    new = []
    for tok, freq in cnt.most_common():
        if freq < C.MIN_TOKEN_FREQ:
            break
        if len(tokenizer.tokenize(tok)) > 1:      # tokenizer shatters it -> worth adding
            new.append(tok)
            if len(new) >= C.MAX_NEW_TOKENS:
                break
    if new:
        tokenizer.add_tokens(new)
        model.resize_token_embeddings(len(tokenizer))
    return len(new)
