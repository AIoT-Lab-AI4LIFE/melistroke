"""Vietnamese-note HACED regression tests; no external model download needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import RobertaConfig, RobertaModel

from run_haced import deep_merge
from src.haced.benchmark import HACEDDataset, _visit_note_text, make_collate
from src.haced.model import HACEDModel


class TinyTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False, **kwargs):
        ids = [3 + ord(char) % 30 for char in text if not char.isspace()]
        return self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [1, *ids, 2]

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        values = [self.encode(text, add_special_tokens=True)[:max_length] for text in texts]
        length = max(map(len, values))
        ids = torch.zeros((len(values), length), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for idx, row in enumerate(values):
            ids[idx, :len(row)] = torch.tensor(row)
            mask[idx, :len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class TinyXLMTokenizer(TinyTokenizer):
    cls_token_id = 1
    sep_token_id = 2

    @property
    def build_inputs_with_special_tokens(self):
        raise AttributeError("XLM-R tokenizer variant without the legacy method")

    def encode(self, text, add_special_tokens=False, **kwargs):
        ids = [3 + ord(char) % 30 for char in text if not char.isspace()]
        return [self.cls_token_id, *ids, self.sep_token_id] if add_special_tokens else ids


def _dataset() -> HACEDDataset:
    visit = {
        "admit_time": "2026-01-01",
        "demographics": {"age": 65, "sex": "F"},
        "diagnoses_icd": [],
        "labs": [],
        "notes": {"discharge": "ENGLISH_SENTINEL_DO_NOT_USE"},
        "notes_vi": {"discharge": "Tiền sử tăng huyết áp. " * 6, "radiology": "Không thấy nhồi máu mới."},
        "target_like_features": {
            "target_icd_family": 0,
            "prior_or_sequelae_icd": 0,
            "traumatic_intracranial_hemorrhage": 0,
            "note_target_mention": 1,
            "note_ruleout_language": 0,
            "focal_neuro_symptom": 0,
        },
    }
    return HACEDDataset(
        records=[{"patient_id": "1", "input_visits": [visit]}],
        labels=np.array([[0, 1, 1]], dtype=np.float32),
        label_masks=np.ones((1, 3), dtype=np.float32),
        meta_idx=np.array([0]),
        icd_codes=["10:I63"],
        include_icd_other_bucket=True,
        lab_names=["glucose"],
        rationale_map={},
        max_visits=2,
        use_rationale=False,
        use_notes=True,
        note_mode="visit",
        note_text_key="notes_vi",
    )


def test_vietnamese_notes_never_fall_back_to_english() -> None:
    ds = _dataset()
    item = ds[0]
    assert "Tiền sử" in item["visit_note_texts"][0]
    assert "ENGLISH_SENTINEL" not in item["visit_note_texts"][0]
    assert item["target_like_features"][0, 3] == 1
    with pytest.raises(ValueError, match="refusing English fallback"):
        _visit_note_text({"notes": {"discharge": "English only"}}, note_text_key="notes_vi")


def test_chunking_keeps_head_and_tail_and_masks_empty_visits() -> None:
    tokenizer = TinyTokenizer()
    ds = _dataset()
    sample = ds[0]
    sample["visit_note_texts"][0] = "abcdefghij1234567890"
    collate = make_collate(
        tokenizer, max_reason_len=8, use_notes=True, max_note_len=6,
        note_mode="visit", max_note_chunks=2,
    )
    batch = collate([sample])
    assert batch["note_ids"].shape == (1, 2, 2, 6)
    assert batch["note_mask"][0, 1].sum() == 0
    assert batch["note_ids"][0, 0, 0].tolist() == tokenizer.encode("abcd", True)
    assert batch["note_ids"][0, 0, 1].tolist() == tokenizer.encode("7890", True)


def test_xlmr_special_token_fallback_and_legacy_shape() -> None:
    sample = _dataset()[0]
    batch = make_collate(
        TinyXLMTokenizer(), max_reason_len=8, use_notes=True,
        max_note_len=16, note_mode="visit", max_note_chunks=2,
    )([sample])
    assert batch["note_ids"].ndim == 4
    assert batch["note_ids"][0, 0, 0, 0] == 1
    assert batch["note_mask"][0, 1].sum() == 0

    old_batch = make_collate(
        TinyTokenizer(), max_reason_len=8, use_notes=True,
        max_note_len=16, note_mode="visit",
    )([sample])
    assert old_batch["note_ids"].ndim == 3


def test_vietnamese_encoder_end_to_end_backprop(monkeypatch) -> None:
    cfg = RobertaConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64, pad_token_id=0,
    )
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", lambda *a, **k: RobertaModel(cfg))
    model = HACEDModel(
        num_icd_codes=2, num_lab_items=1, demo_input_dim=8, num_classes=3,
        embed_dim=8, hidden_dim=16, dropout=0.0, longformer_name="tiny-roberta",
        use_notes=True, max_visits=2, note_encoder_trainable_layers=2,
        time_attn_dim=8, transformer_heads=2, horizon_days=[7, 30, 90],
        pair_ranking_weight=0.0, gate_prior_weight=0.0,
    )
    model.train()
    assert not any(p.requires_grad for p in model.note_enc.model.encoder.layer[0].parameters())
    assert all(p.requires_grad for p in model.note_enc.model.encoder.layer[-1].parameters())
    batch = make_collate(
        TinyTokenizer(), max_reason_len=8, use_notes=True, max_note_len=16,
        note_mode="visit", max_note_chunks=2,
    )([_dataset()[0]])
    output = model(batch)
    assert output["logits"].shape == (1, 3)
    output["logits"].sum().backward()
    assert model.note_enc.model.encoder.layer[-1].attention.self.query.weight.grad is not None
    assert model.note_enc.model.encoder.layer[0].attention.self.query.weight.grad is None


def test_all_three_variants_use_only_original_vietnamese_and_no_mimic_haced_weights() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/haced_stroke_internal_admission.yaml"
    cfg = yaml.safe_load(path.read_text())
    names = {
        "scratch_vihealthbert": "demdecuong/vihealthbert-base-syllable",
        "scratch_xlmr": "FacebookAI/xlm-roberta-base",
        "scratch_phobert": "vinai/phobert-base-v2",
    }
    assert cfg["model"]["transformer_heads"] == 4
    for variant, encoder in names.items():
        exp = cfg["experiments"][variant]
        data = deep_merge(cfg["data"], exp["data"])
        model = deep_merge(cfg["model"], exp["model"])
        training = deep_merge(cfg["training"], exp["training"])
        assert exp["execution"] == "train_from_scratch"
        assert data["note_text_key"] == "notes_vi"
        assert data["notes_language"] == "vi_original"
        assert model["note_encoder_name"] == encoder
        assert model["note_encoder_trainable_layers"] == 2
        assert training["init_checkpoint"] is None
        assert training["max_note_chunks"] > 1
