"""Vietnamese text encoders for the admission notes.

The notes are short -- median 113 words, max 235 -- so 256 tokens covers every admission
and no long-context model is needed.

Three encoders are registered, chosen to answer two questions rather than to pile up
baselines: does *medical* Vietnamese pretraining beat *general* Vietnamese (ViHealthBERT
vs PhoBERT), and does Vietnamese-specific pretraining beat multilingual (both vs
multilingual-e5)?

Word segmentation is the trap here. PhoBERT and ViHealthBERT were pretrained on text
segmented by VnCoreNLP, where "tăng huyết áp" is one token rather than three. Feeding them
raw text degrades them silently -- nothing errors, the numbers are just quietly worse. So
`requires_segmentation` is declared per encoder and `encode_corpus` refuses to guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    """Everything that differs between encoders, in one place.

    `prefix` matters: e5 was trained with "query: " / "passage: " markers and loses
    accuracy without them, while PhoBERT-family models expect no prefix at all.
    """

    key: str
    hf_id: str
    requires_segmentation: bool
    prefix: str = ""
    max_length: int = 256
    # Mean pooling over real tokens beats [CLS] for frozen encoders: PhoBERT and
    # ViHealthBERT never trained a sentence-level objective, so their [CLS] carries little
    # on its own. Kept explicit because the cross-attention path consumes token states and
    # only the diagnostic pooled vector uses this.
    pooling: str = "mean"


ENCODERS: dict[str, EncoderSpec] = {
    "vihealthbert": EncoderSpec(
        key="vihealthbert",
        hf_id="demdecuong/vihealthbert-base-word",
        requires_segmentation=True,
    ),
    "phobert": EncoderSpec(
        key="phobert",
        hf_id="vinai/phobert-base-v2",
        requires_segmentation=True,
    ),
    "e5": EncoderSpec(
        key="e5",
        hf_id="intfloat/multilingual-e5-base",
        requires_segmentation=False,
        prefix="query: ",
    ),
}


def encoder_spec(key: str) -> EncoderSpec:
    if key not in ENCODERS:
        raise ValueError(f"Unknown encoder '{key}'. Available: {sorted(ENCODERS)}")
    return ENCODERS[key]


# --------------------------------------------------------------------------------------
# Word segmentation
# --------------------------------------------------------------------------------------


def segment_texts(texts: Iterable[str], method: str = "underthesea") -> list[str]:
    """Word-segment Vietnamese text for the PhoBERT-family tokenizers.

    "none" is allowed but never chosen implicitly -- see `prepare_texts`.
    """
    texts = list(texts)
    if method == "none":
        return texts
    if method == "underthesea":
        from underthesea import word_tokenize

        return [word_tokenize(text, format="text") if text.strip() else text for text in texts]
    if method == "vncorenlp":
        import py_vncorenlp

        segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"])
        segmented = []
        for text in texts:
            if not text.strip():
                segmented.append(text)
                continue
            segmented.append(" ".join(" ".join(s) for s in segmenter.word_segment(text)))
        return segmented
    raise ValueError(f"Unknown segmentation method '{method}'. Use underthesea, vncorenlp or none.")


def prepare_texts(texts: Iterable[str], spec: EncoderSpec, segmentation: str) -> list[str]:
    """Segment (if the encoder needs it) and apply the encoder's prefix.

    Refuses to run an encoder that wants segmentation without any, rather than returning
    quietly degraded embeddings that would look fine in the CSV.
    """
    texts = list(texts)
    if spec.requires_segmentation and segmentation == "none":
        raise ValueError(
            f"Encoder '{spec.key}' was pretrained on word-segmented text; running it on raw "
            f"text degrades it silently. Pass segmentation='underthesea' or 'vncorenlp', or "
            f"use an encoder with requires_segmentation=False (e.g. 'e5')."
        )
    if not spec.requires_segmentation and segmentation != "none":
        raise ValueError(
            f"Encoder '{spec.key}' uses its own subword tokenizer and must not be pre-segmented; "
            f"pass segmentation='none'."
        )
    prepared = segment_texts(texts, segmentation) if spec.requires_segmentation else texts
    return [f"{spec.prefix}{text}" for text in prepared]


def default_segmentation(spec: EncoderSpec) -> str:
    return "underthesea" if spec.requires_segmentation else "none"


# --------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------


def tokenize_corpus(texts: list[str], spec: EncoderSpec):
    """Tokenize to fixed-length ids. Used directly by the LoRA path."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=spec.max_length,
        return_tensors="np",
    )
    return (
        encoded["input_ids"].astype(np.int64),
        encoded["attention_mask"].astype(np.int8),
    )


def encode_corpus(
    texts: list[str],
    spec: EncoderSpec,
    device: str = "cuda",
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the frozen encoder once over the corpus, returning token states and mask.

    Computing this outside cross-validation is not leakage: a pretrained encoder never
    sees a label, so it is a fixed transform of the text -- the same vector regardless of
    which fold the admission lands in. Only the supervised parts (imputation, scaling, the
    fusion head) are fitted inside the fold.

    Returns float16 states of shape (n, max_length, hidden) -- ~380MB for 967 admissions
    at 256x768, small enough to memory-map per worker.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    model = AutoModel.from_pretrained(spec.hf_id).to(device).eval()

    states: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=spec.max_length,
                return_tensors="pt",
            ).to(device)
            hidden = model(**encoded).last_hidden_state
            states.append(hidden.to(torch.float16).cpu().numpy())
            masks.append(encoded["attention_mask"].cpu().numpy().astype(np.int8))

    return np.concatenate(states, axis=0), np.concatenate(masks, axis=0)


def mean_pool(states: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mask-aware mean over tokens. Padding must not dilute the average."""
    weights = mask.astype(np.float32)[..., None]
    total = (states.astype(np.float32) * weights).sum(axis=1)
    count = np.clip(weights.sum(axis=1), 1e-6, None)
    return total / count


# --------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------

EMBEDDINGS_FILE = "token_states.npy"
MASK_FILE = "attention_mask.npy"
INPUT_IDS_FILE = "input_ids.npy"
KEYS_FILE = "keys.npy"


def cache_dir(root: str | Path, encoder_key: str) -> Path:
    return Path(root) / encoder_key


def save_cache(
    root: str | Path,
    encoder_key: str,
    keys: list[str],
    states: np.ndarray | None,
    mask: np.ndarray,
    input_ids: np.ndarray | None,
) -> Path:
    out = cache_dir(root, encoder_key)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / KEYS_FILE, np.asarray(keys, dtype=object), allow_pickle=True)
    np.save(out / MASK_FILE, mask)
    if states is not None:
        np.save(out / EMBEDDINGS_FILE, states)
    if input_ids is not None:
        np.save(out / INPUT_IDS_FILE, input_ids)
    return out


class TextStore:
    """Lazily memory-mapped token states, addressed by treatment code.

    Addressed by code rather than row position on purpose: `build_dataset` drops
    unlabelled rows, so a positional index would silently shift the text one admission
    off its features -- a bug that leaves every score plausible and every score wrong.

    The arrays are memory-mapped and opened lazily so that cloning this object across the
    25 outer folds, and shipping it to worker processes, stays cheap: only the path
    crosses the boundary, and the OS page cache shares one copy of the file.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._keys: dict[str, int] | None = None
        self._states = None
        self._mask = None
        self._input_ids = None

    def _load_keys(self) -> dict[str, int]:
        if self._keys is None:
            keys = np.load(self.path / KEYS_FILE, allow_pickle=True)
            self._keys = {str(key): index for index, key in enumerate(keys)}
        return self._keys

    @property
    def has_states(self) -> bool:
        return (self.path / EMBEDDINGS_FILE).exists()

    @property
    def has_input_ids(self) -> bool:
        return (self.path / INPUT_IDS_FILE).exists()

    def _rows(self, codes: Iterable[str]) -> np.ndarray:
        keys = self._load_keys()
        missing = [str(code) for code in codes if str(code) not in keys]
        if missing:
            raise KeyError(
                f"{len(missing)} admission(s) have no cached text in {self.path}, e.g. {missing[:3]}. "
                f"Re-run tools/build_text_embeddings.py after the cohort changes."
            )
        return np.asarray([keys[str(code)] for code in codes], dtype=np.int64)

    def _array(self, attribute: str, filename: str):
        """Memory-map one cached array on first use.

        One loader per array on purpose. Loading several together means any caller that
        needs only one -- `hidden_size` wants the states -- leaves the others unset while
        marking the group as loaded, and the next reader gets None.
        """
        cached = getattr(self, attribute)
        if cached is None:
            path = self.path / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing. Build it with tools/build_text_embeddings.py."
                )
            cached = np.load(path, mmap_mode="r")
            setattr(self, attribute, cached)
        return cached

    def states(self, codes: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Token states and mask for the given admissions (frozen-encoder path)."""
        states = self._array("_states", EMBEDDINGS_FILE)
        mask = self._array("_mask", MASK_FILE)
        rows = self._rows(codes)
        return np.asarray(states[rows], dtype=np.float32), np.asarray(mask[rows])

    def input_ids(self, codes: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Token ids and mask for the given admissions (LoRA path)."""
        input_ids = self._array("_input_ids", INPUT_IDS_FILE)
        mask = self._array("_mask", MASK_FILE)
        rows = self._rows(codes)
        return np.asarray(input_ids[rows]), np.asarray(mask[rows])

    @property
    def hidden_size(self) -> int:
        return int(self._array("_states", EMBEDDINGS_FILE).shape[-1])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"TextStore({self.path})"
