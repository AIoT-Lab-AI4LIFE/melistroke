"""Cross-attention fusion of structured admission features with the admission note.

Structured features are grouped into a handful of *concept tokens* -- severity, vitals,
comorbidity, demographics -- and each attends over the note's token states. So the query
is a clinical concept and the answer is "which span of this note speaks to it", which is
also what makes the attention weights readable afterwards.

Two commitments follow from having only 164 poor outcomes:

Gated residual. `fused = tokens + g * attn_out` with a learned per-concept gate. If the
note carries nothing, g goes to zero and the model degrades to the structured-only model
rather than to noise. Fusion that cannot fall back is fusion that must overfit.

Everything supervised is fitted inside the fold. The frozen encoder ran once over the
corpus and never saw a label, so its states are a fixed transform -- but imputation,
scaling, the projections, the attention and the head are all fitted on the training fold
only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from .data import TEXT_KEY_COLUMN, FeatureSet
from .preprocess import build_preprocessor
from .text import TextStore, encoder_spec


@dataclass(frozen=True)
class ConceptGroup:
    """One structured concept and the columns that express it."""

    name: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    def feature_set(self) -> FeatureSet:
        return FeatureSet(name=self.name, numeric=self.numeric, categorical=self.categorical)


def parse_concept_groups(spec: dict[str, dict]) -> list[ConceptGroup]:
    """Build concept groups from their config block."""
    groups = []
    for name, block in spec.items():
        numeric = tuple(block.get("numeric") or ())
        categorical = tuple(block.get("categorical") or ())
        if not numeric and not categorical:
            raise ValueError(f"Concept group '{name}' is empty.")
        groups.append(ConceptGroup(name=name, numeric=numeric, categorical=categorical))
    if not groups:
        raise ValueError("No concept groups defined; cross-attention needs at least one query token.")
    return groups


# --------------------------------------------------------------------------------------
# Torch module
# --------------------------------------------------------------------------------------


def _build_module(concept_dims: list[int], text_dim: int, d_model: int, n_heads: int, dropout: float):
    """Defined inside a function so importing this module never requires torch."""
    import torch
    from torch import nn

    class CrossAttentionFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.concept_proj = nn.ModuleList(
                [nn.Linear(dim, d_model) for dim in concept_dims]
            )
            self.text_proj = nn.Linear(text_dim, d_model)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
            )
            self.gate = nn.Linear(2 * d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_model * len(concept_dims), d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )

        def forward(self, concepts, text_states, text_mask, return_attention: bool = False):
            # One query token per clinical concept.
            tokens = torch.stack(
                [proj(concept) for proj, concept in zip(self.concept_proj, concepts)], dim=1
            )  # (B, C, d)
            keys = self.text_proj(text_states)  # (B, L, d)

            # key_padding_mask marks positions to IGNORE, so it is the negation of the
            # tokenizer's attention mask. Getting this backwards makes the model attend to
            # padding only, which trains without complaint.
            pad_mask = text_mask == 0
            attn_out, attn_weights = self.attn(
                tokens, keys, keys, key_padding_mask=pad_mask, need_weights=return_attention
            )

            gate = torch.sigmoid(self.gate(torch.cat([tokens, attn_out], dim=-1)))
            fused = self.norm(tokens + gate * attn_out)
            logits = self.head(fused.flatten(1)).squeeze(-1)
            if return_attention:
                return logits, attn_weights, gate.mean(dim=(1, 2))
            return logits

    return CrossAttentionFusion()


# --------------------------------------------------------------------------------------
# sklearn estimator
# --------------------------------------------------------------------------------------


class CrossAttentionClassifier(ClassifierMixin, BaseEstimator):
    """Cross-attention fusion behind a scikit-learn interface.

    ClassifierMixin must precede BaseEstimator. scikit-learn reads the estimator type off
    `__sklearn_tags__` through the MRO, so with the bases reversed BaseEstimator answers
    first, the estimator is taken for a regressor, and `average_precision` scores every
    candidate as NaN -- the inner search then "tunes" by picking arbitrarily, and the run
    still produces a full set of plausible numbers.

    Plugging into the existing estimator API is what lets the multimodal arm reuse the
    same nested, repeated, patient-grouped CV as the structured models -- the two are then
    compared under identical splits rather than across two harnesses.

    `text_cache` is a path, never an array: RandomizedSearchCV clones the estimator for
    every candidate, and a cloned 380MB array per candidate per worker would exhaust the
    machine. The store memory-maps lazily instead.
    """

    def __init__(
        self,
        concept_groups: dict[str, dict] | None = None,
        text_cache: str | None = None,
        finetune_mode: str = "freeze",
        encoder_key: str | None = None,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        batch_size: int = 32,
        patience: int = 6,
        val_fraction: float = 0.15,
        pos_weight: float = 1.0,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_target_modules: tuple[str, ...] = ("query", "value"),
        encoder_lr: float = 2e-5,
        device: str = "auto",
        random_state: int = 0,
    ):
        # sklearn contract: store every argument unchanged and derive nothing here, or
        # clone() silently drops the derived state.
        self.concept_groups = concept_groups
        self.text_cache = text_cache
        self.finetune_mode = finetune_mode
        self.encoder_key = encoder_key
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.val_fraction = val_fraction
        self.pos_weight = pos_weight
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.encoder_lr = encoder_lr
        self.device = device
        self.random_state = random_state

    # -- plumbing ----------------------------------------------------------------------

    def _resolve_device(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _concept_arrays(self, X: pd.DataFrame, fit: bool) -> list[np.ndarray]:
        """Preprocess each concept group into its own dense block.

        Per-group preprocessors keep the concept -> token mapping exact. Running one
        shared ColumnTransformer and slicing its output by name afterwards works until a
        one-hot category count shifts between folds, at which point the slices move and
        the mistake is invisible.
        """
        blocks = []
        for group in self._groups_:
            if fit:
                pre = build_preprocessor(group.feature_set(), impute=True)
                block = pre.fit_transform(X)
                self._preprocessors_[group.name] = pre
            else:
                block = self._preprocessors_[group.name].transform(X)
            blocks.append(np.asarray(block, dtype=np.float32))
        return blocks

    def _text_batch(self, codes, device):
        import torch

        if self.finetune_mode == "freeze":
            states, mask = self._store_.states(codes)
            return (
                torch.as_tensor(states, dtype=torch.float32, device=device),
                torch.as_tensor(np.asarray(mask), dtype=torch.long, device=device),
            )
        ids, mask = self._store_.input_ids(codes)
        return (
            torch.as_tensor(np.asarray(ids), dtype=torch.long, device=device),
            torch.as_tensor(np.asarray(mask), dtype=torch.long, device=device),
        )

    def _encode(self, text_input, mask):
        """Freeze: the input already is the token states. LoRA: run the encoder now."""
        if self.finetune_mode == "freeze":
            return text_input
        return self._encoder_(input_ids=text_input, attention_mask=mask).last_hidden_state

    def _build_encoder(self, device):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        spec = encoder_spec(self.encoder_key)
        encoder = AutoModel.from_pretrained(spec.hf_id)
        config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=list(self.lora_target_modules),
            bias="none",
        )
        return get_peft_model(encoder, config).to(device)

    # -- fit / predict -------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y):
        import torch
        from torch import nn

        if self.concept_groups is None:
            raise ValueError("concept_groups is required.")
        if self.text_cache is None:
            raise ValueError("text_cache is required.")
        if self.finetune_mode not in {"freeze", "lora"}:
            raise ValueError(f"finetune_mode must be 'freeze' or 'lora', got {self.finetune_mode!r}")
        if self.finetune_mode == "lora" and not self.encoder_key:
            raise ValueError("finetune_mode='lora' needs encoder_key.")
        if TEXT_KEY_COLUMN not in X.columns:
            raise ValueError(f"X must carry '{TEXT_KEY_COLUMN}' to address the text cache.")

        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self._groups_ = parse_concept_groups(self.concept_groups)
        self._preprocessors_: dict[str, Any] = {}
        self._store_ = TextStore(self.text_cache)
        device = self._resolve_device()
        torch.manual_seed(self.random_state)

        # Hold out a slice of the *training* fold to choose the stopping epoch. The outer
        # test fold is untouched, so the reported score stays honest. This split is
        # stratified but not grouped; with 5 of 962 patients having a second admission the
        # bias on the epoch choice is negligible, and the outer CV is grouped where it counts.
        idx = np.arange(len(X))
        train_idx, val_idx = train_test_split(
            idx,
            test_size=self.val_fraction,
            stratify=y,
            random_state=self.random_state,
        )

        X_train = X.iloc[train_idx]
        concepts_train = self._concept_arrays(X_train, fit=True)
        concepts_val = self._concept_arrays(X.iloc[val_idx], fit=False)
        concept_dims = [block.shape[1] for block in concepts_train]

        if self.finetune_mode == "freeze":
            text_dim = self._store_.hidden_size
            self._encoder_ = None
        else:
            self._encoder_ = self._build_encoder(device)
            text_dim = int(self._encoder_.config.hidden_size)

        self._module_ = _build_module(
            concept_dims, text_dim, self.d_model, self.n_heads, self.dropout
        ).to(device)

        params = [{"params": self._module_.parameters(), "lr": self.lr}]
        if self._encoder_ is not None:
            trainable = [p for p in self._encoder_.parameters() if p.requires_grad]
            params.append({"params": trainable, "lr": self.encoder_lr})
        optimizer = torch.optim.AdamW(params, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(self.pos_weight), device=device)
        )

        codes = X[TEXT_KEY_COLUMN].astype(str).to_numpy()
        rng = np.random.default_rng(self.random_state)
        best_score, best_state, waited = -np.inf, None, 0

        for _ in range(int(self.epochs)):
            self._module_.train()
            if self._encoder_ is not None:
                self._encoder_.train()
            order = rng.permutation(len(train_idx))
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                if len(batch) < 2:  # a 1-sample batch breaks LayerNorm statistics
                    continue
                rows = train_idx[batch]
                text_input, mask = self._text_batch(codes[rows], device)
                concepts = [
                    torch.as_tensor(block[batch], device=device) for block in concepts_train
                ]
                targets = torch.as_tensor(y[rows], device=device)

                optimizer.zero_grad()
                states = self._encode(text_input, mask)
                loss = criterion(self._module_(concepts, states, mask), targets)
                loss.backward()
                optimizer.step()

            score = self._score(X.iloc[val_idx], concepts_val, codes[val_idx], y[val_idx], device)
            if score > best_score:
                best_score, waited = score, 0
                best_state = {
                    "module": {k: v.detach().cpu().clone() for k, v in self._module_.state_dict().items()},
                    "encoder": (
                        None
                        if self._encoder_ is None
                        else {k: v.detach().cpu().clone() for k, v in self._encoder_.state_dict().items()}
                    ),
                }
            else:
                waited += 1
                if waited >= self.patience:
                    break

        if best_state is not None:
            self._module_.load_state_dict(best_state["module"])
            if self._encoder_ is not None and best_state["encoder"] is not None:
                self._encoder_.load_state_dict(best_state["encoder"])
        self.best_val_score_ = float(best_score)
        return self

    def _score(self, X_val, concepts_val, codes_val, y_val, device) -> float:
        scores = self._forward(X_val, concepts_val, codes_val, device)
        if len(np.unique(y_val)) < 2:
            return float("nan")
        return float(average_precision_score(y_val, scores))

    def _forward(self, X_val, concepts, codes, device, return_attention: bool = False):
        import torch

        self._module_.eval()
        if self._encoder_ is not None:
            self._encoder_.eval()
        outputs, attentions, gates = [], [], []
        with torch.no_grad():
            for start in range(0, len(X_val), self.batch_size):
                sl = slice(start, start + self.batch_size)
                text_input, mask = self._text_batch(codes[sl], device)
                blocks = [torch.as_tensor(block[sl], device=device) for block in concepts]
                states = self._encode(text_input, mask)
                if return_attention:
                    logits, weights, gate = self._module_(blocks, states, mask, return_attention=True)
                    attentions.append(weights.cpu().numpy())
                    gates.append(gate.cpu().numpy())
                else:
                    logits = self._module_(blocks, states, mask)
                outputs.append(torch.sigmoid(logits).cpu().numpy())
        scores = np.concatenate(outputs)
        if return_attention:
            return scores, np.concatenate(attentions), np.concatenate(gates)
        return scores

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        device = self._resolve_device()
        concepts = self._concept_arrays(X, fit=False)
        codes = X[TEXT_KEY_COLUMN].astype(str).to_numpy()
        scores = self._forward(X, concepts, codes, device)
        return np.column_stack([1.0 - scores, scores])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def explain(self, X: pd.DataFrame):
        """Attention weights per concept over note tokens, plus the mean fusion gate.

        The gate is the honest diagnostic: near zero means the note contributed nothing
        and the model fell back to the structured features, whatever the AUPRC says.
        """
        device = self._resolve_device()
        concepts = self._concept_arrays(X, fit=False)
        codes = X[TEXT_KEY_COLUMN].astype(str).to_numpy()
        scores, attention, gates = self._forward(X, concepts, codes, device, return_attention=True)
        return {
            "scores": scores,
            "attention": attention,
            "gate": gates,
            "concepts": [group.name for group in self._groups_],
        }
