"""
Build (model, tokenizer) per model key, handle the three tokenizer families, and the
optional subword vocab extension.

- subword / char (mDeBERTa, mmBERT, CAMeLBERT, CANINE): `AutoModelForSequenceClassification`.
- byte (ByT5): no HF seq-classification head exists for T5, so we wrap `T5EncoderModel`
  with mean-pooling + a linear head (`ByT5ForSequenceClassification`), Trainer-compatible.
  It is a plain `nn.Module` whose encoder shares its embedding tensor; its `state_dict`
  drops the alias so the Trainer's safetensors checkpoint save works (transformers 5).
"""
from __future__ import annotations

import functools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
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

    # Trainer(activation_checkpointing=True) calls these on the model it is given
    # (transformers 5 name; "gradient checkpointing" before v5).
    def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None,
                                        every_n_layers: int = 1, offload: bool = False):
        self.encoder.activation_checkpointing_enable(
            activation_checkpointing_kwargs=activation_checkpointing_kwargs,
            every_n_layers=every_n_layers, offload=offload)

    def activation_checkpointing_disable(self):
        self.encoder.activation_checkpointing_disable()

    # The alias state_dict() drops. Trainer's best-model reload reports it as missing,
    # matches it against this list and then calls tie_weights() (transformers 5).
    _keys_to_ignore_on_save = ["encoder.encoder.embed_tokens.weight"]

    def tie_weights(self):
        self.encoder.encoder.embed_tokens.weight = self.encoder.shared.weight

    def state_dict(self, *args, **kwargs):
        """Drop aliased entries (T5's `shared.weight` == `encoder.embed_tokens.weight`):
        transformers 5 saves a non-PreTrainedModel with `safetensors.save_file`, which
        refuses shared tensors. The best-model reload is non-strict `load_state_dict`, and
        loading the kept key restores the alias too (same tensor)."""
        sd = super().state_dict(*args, **kwargs)
        seen = set()
        for k in list(sd):
            v = sd[k]
            if isinstance(v, torch.Tensor) and v.numel() > 0:
                if v.data_ptr() in seen:
                    del sd[k]
                else:
                    seen.add(v.data_ptr())
                    if not v.is_contiguous():   # v5 T5 weights can be strided views;
                        sd[k] = v.contiguous()  # safetensors refuses those
        return sd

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
    otherwise shatter into pieces or map to UNK, as new whole-word vocab items whose
    embeddings start at the mean of the pretrained vocabulary's embeddings.
    Returns the number of tokens added. No-op for char/byte families or when disabled.

    Also adds the single characters the tokenizer maps to UNK, and strips the space
    before each added word (`lstrip`); both in `extend_tokenizer`, measured 2026-11-27.

    Two details matter (both measured, worklog §9.2):
      - `single_word=True`: by default an added token also matches INSIDE longer words
        (an added "ša" would cut "šarru" into "ša"+"rru"), which mangled mDeBERTa's
        segmentation (normalization 1.75 -> 2.09 tokens/word).
      - explicit mean init: mDeBERTa's embedding matrix (251,000 rows) is larger than its
        tokenizer (250,102), so new ids land on untrained padding rows and
        `resize_token_embeddings` shrinks instead of mean-initialising them."""
    if not C.EXTEND_VOCAB or C.MODELS[model_key]["family"] != "subword":
        return 0
    old_len = len(tokenizer)
    if not extend_tokenizer(tokenizer, train_texts):
        return 0
    model.resize_token_embeddings(len(tokenizer))
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        emb[old_len:len(tokenizer)] = emb[:old_len].mean(0, keepdim=True)
        if C.EMB_INIT != "mean":
            init_new_embeddings(model_key, emb, tokenizer, old_len)
    return len(tokenizer) - old_len


# Filled by init_new_embeddings: how many added tokens got which initialization
# (train.py copies it into the run JSON).
LAST_INIT_STATS: dict = {}


def _is_cuneiform(ch: str) -> bool:
    # Cuneiform (U+12000-123FF), Cuneiform Numbers and Punctuation (U+12400-1247F),
    # Early Dynastic Cuneiform (U+12480-1254F)
    return 0x12000 <= ord(ch) <= 0x1254F


_INDEX = str.maketrans("", "", "₀₁₂₃₄₅₆₇₈₉ₓ")


@functools.lru_cache(maxsize=1)
def sign_readings() -> dict[str, list[str]]:
    """Single cuneiform codepoint -> its distinct reading FORMS in the sign list
    (unweighted: no corpus frequencies). The homophone index is stripped (dur₅ -> dur,
    barₓ -> bar), since it only tells homophones apart; tokenized, it became digits that
    dominated the signs with many indexed readings (measured 2026-12-23). Readings of one
    sign that become identical count once. Multi-sign entries (compounds, logogram
    sequences) are left out: the Unicode level is fed one codepoint per token
    (data.unsegment)."""
    import pandas as pd
    sl = pd.read_csv(C.SIGN_LIST, dtype=str, keep_default_na=False)
    out: dict[str, list[str]] = {}
    for reading, cun in zip(sl["reading"], sl["cuneiform"]):
        form = reading.translate(_INDEX)
        if len(cun) == 1 and form and form not in out.setdefault(cun, []):
            out[cun].append(form)
    return out


def _piece_ids(orig_tok, text: str) -> list[int]:
    """Ids of `text`'s pieces under the original tokenizer, without the word-boundary
    marker pieces ('▁', 'Ġ', or empty) and without UNK."""
    ids = orig_tok(text, add_special_tokens=False)["input_ids"]
    unk = orig_tok.unk_token_id
    toks = orig_tok.convert_ids_to_tokens(ids)
    return [i for i, t in zip(ids, toks)
            if i != unk and t.strip("▁Ġ ").strip() != ""]


def init_new_embeddings(model_key: str, emb, tokenizer, old_len: int) -> None:
    """Re-initialize the added rows emb[old_len:] per config.EMB_INIT (rows that get no
    other value keep the global mean already written there). Embeds text with a fresh
    copy of the ORIGINAL tokenizer, so added tokens never embed themselves."""
    import unicodedata
    from transformers import AutoTokenizer
    orig = AutoTokenizer.from_pretrained(C.MODELS[model_key]["hf"])
    base = emb[:old_len]
    added = {i: t for t, i in tokenizer.get_added_vocab().items() if i >= old_len}

    def mean_of_pieces(text: str):
        ids = _piece_ids(orig, unicodedata.normalize("NFKC", text))
        return base[ids].mean(0) if ids else None

    stats = {"init": C.EMB_INIT, "added": len(added), "from_init": 0, "kept_mean": 0,
             "signs": 0, "readings_per_sign_median": None}
    n_readings = []
    for i, tok in sorted(added.items()):
        tok = tok.strip()
        vec = None
        if C.EMB_INIT == "readings":
            if tok and all(_is_cuneiform(ch) for ch in tok):
                stats["signs"] += 1
                per_sign = []
                for ch in tok:
                    vs = [v for v in (mean_of_pieces(r) for r in sign_readings().get(ch, []))
                          if v is not None]
                    if vs:
                        per_sign.append(torch.stack(vs).mean(0))
                        n_readings.append(len(vs))
                if len(per_sign) == len(tok):          # every sign of the token covered
                    vec = torch.stack(per_sign).mean(0)
        else:
            raise ValueError(f"unknown EMB_INIT {C.EMB_INIT!r}")
        if vec is None:
            stats["kept_mean"] += 1
        else:
            emb[i] = vec.to(emb.dtype)
            stats["from_init"] += 1
    if n_readings:
        stats["readings_per_sign_median"] = float(np.median(n_readings))
    LAST_INIT_STATS.clear()
    LAST_INIT_STATS.update(stats)
    print(f"[init {C.EMB_INIT}] {stats}", flush=True)


def extend_tokenizer(tokenizer, train_texts: list[str]) -> int:
    """The tokenizer half of `maybe_extend_vocab` (also used by calibrate_chunk_cap.py,
    so the chunk cap is measured on exactly the trained tokenization). Adds the
    extension tokens to `tokenizer` in place; returns how many were added."""
    from transformers import AddedToken
    cnt: Counter[str] = Counter()
    for t in train_texts:
        cnt.update(t.split())
    new = []
    for tok, freq in cnt.most_common():
        if freq < C.MIN_TOKEN_FREQ:
            break
        pieces = tokenizer.tokenize(tok)
        # add it if the tokenizer shatters it, OR maps (part of) it to UNK: WordPiece
        # (CAMeLBERT) turns an unknown cuneiform sign into ONE [UNK], which the
        # "shattered" test alone never catches.
        if len(pieces) > 1 or (tokenizer.unk_token is not None
                               and tokenizer.unk_token in pieces):
            new.append(tok)
            if len(new) >= C.MAX_NEW_TOKENS:
                break
    # Characters the tokenizer cannot represent at all (WordPiece/CAMeLBERT: ṣ, ḫ, ŋ,
    # subscript digits, ⸢⸣ ...) turn every rare word that contains one into a single
    # [UNK]. Adding them as plain (not single_word) tokens splits such words around the
    # character instead (CAMeLBERT transliteration UNK 5.3% -> 0.4%, worklog §9.2).
    # (Next to nothing for mmBERT, which has byte fallback, or mDeBERTa.)
    # Tested word-initially AND word-internally ("a"+ch): WordPiece may know "ē" but not
    # "##ē", which still turns "nēpešu" into one [UNK].
    chars = sorted({ch for t in train_texts for ch in t if not ch.isspace()})
    unk = tokenizer.unk_token
    unk_chars = [ch for ch in chars if unk is not None
                 and (unk in tokenizer.tokenize(ch) or unk in tokenizer.tokenize("a" + ch))]
    # A one-character WORD (Akkadian "ē") must not also be added as a single_word token:
    # that version would win and never match inside "nēpešu". The plain character token
    # covers the standalone word too.
    new = [w for w in new if w not in set(unk_chars)]
    old_len = len(tokenizer)
    # lstrip: the added word absorbs the space before it. Without it, SentencePiece
    # (mDeBERTa) emits a lone "▁" piece before every added word: unicode 1.78 -> 1.00
    # tokens per sign, no information lost (each added token is a whole word).
    if new:
        tokenizer.add_tokens([AddedToken(w, single_word=True, lstrip=True) for w in new])
    if unk_chars:
        tokenizer.add_tokens([AddedToken(ch) for ch in unk_chars])
    return len(tokenizer) - old_len
