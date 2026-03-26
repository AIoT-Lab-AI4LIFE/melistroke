import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.text.model_factory import TextModelFactory


_TEXT_ARCH = {
    "clinicalbert": "bert",
    "clinicallongformer": "longformer",
    "clinicalmodernbert": "bert",
    "bioclinicalmodernbert": "bert",
    "gatortron": "bert",
}


class ChunkedNoteTextEncoder:
    def __init__(self, text_cfg: dict, logger=None):
        self.text_cfg = dict(text_cfg)
        self.logger = logger
        self.text_type = str(text_cfg["type"])
        self.text_type_key = self.text_type.lower()
        if self.text_type_key not in _TEXT_ARCH:
            raise ValueError(f"Unsupported text encoder type: {self.text_type}")

        checkpoint = text_cfg.get("hf_checkpoint") or text_cfg.get("tokenizer_checkpoint")
        tokenizer_ckpt = text_cfg.get("tokenizer_checkpoint") or checkpoint
        if checkpoint is None:
            raise ValueError("text hf_checkpoint/tokenizer_checkpoint must be set")

        self.max_length = int(text_cfg.get("max_length", 512))
        self.chunk_overlap = int(text_cfg.get("chunk_overlap", 0))
        self.chunk_pooling = str(text_cfg.get("chunk_pooling", "mean")).lower()
        if self.chunk_pooling not in {"mean", "max"}:
            raise ValueError(
                f"Unsupported chunk_pooling={self.chunk_pooling!r}. Choose from {'mean', 'max'}."
            )
        self.normalize_embeddings = bool(text_cfg.get("normalize_embeddings", True))
        self.batch_size = int(text_cfg.get("batch_size", 8))
        self.device = torch.device(text_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = TextModelFactory.get_tokenizer({"checkpoint": tokenizer_ckpt})
        self.model = TextModelFactory.create_model(
            {
                "model_arch": _TEXT_ARCH[self.text_type_key],
                "checkpoint": checkpoint,
                "dropout_rate": float(text_cfg.get("dropout", 0.1)),
            }
        )
        self.backbone = self.model.backbone.to(self.device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.hidden_dim = int(getattr(self.model.config, "hidden_size", text_cfg.get("input_dim", 768)))
        self.special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.content_max_length = max(8, self.max_length - self.special_tokens)
        self.chunk_step = max(1, self.content_max_length - self.chunk_overlap)
        self.is_longformer = _TEXT_ARCH[self.text_type_key] == "longformer"

    def cache_key(self) -> str:
        payload = {
            "type": self.text_type,
            "checkpoint": self.text_cfg.get("hf_checkpoint"),
            "tokenizer_checkpoint": self.text_cfg.get("tokenizer_checkpoint"),
            "max_length": self.max_length,
            "chunk_overlap": self.chunk_overlap,
            "chunk_pooling": self.chunk_pooling,
            "normalize_embeddings": self.normalize_embeddings,
        }
        return hashlib.md5(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def _log(self, msg: str):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def _chunk_text(self, text: str) -> list[dict]:
        text = "" if text is None else str(text).strip()
        if not text:
            return []

        token_ids = self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if not token_ids:
            return []

        chunks = []
        for start in range(0, len(token_ids), self.chunk_step):
            piece = token_ids[start : start + self.content_max_length]
            if not piece:
                break
            enc = self.tokenizer.prepare_for_model(
                piece,
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_attention_mask=True,
            )
            chunks.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                }
            )
            if start + self.content_max_length >= len(token_ids):
                break
        return chunks

    def _encode_chunk_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self.is_longformer:
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1
            kwargs["global_attention_mask"] = global_attention_mask

        outputs = self.backbone(**kwargs)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0, :]
        if self.normalize_embeddings:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled

    def encode_note_map(self, note_map: dict[int, str], cache_path: str | Path | None = None) -> dict[int, np.ndarray]:
        cache_path = None if cache_path is None else Path(cache_path)
        if cache_path is not None and cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            hadm_ids = data["hadm_id"].astype(np.int64)
            embeddings = data["embeddings"].astype(np.float32)
            self._log(f"Loaded cached note embeddings: {cache_path} | n={len(hadm_ids)}")
            return {int(h): embeddings[i] for i, h in enumerate(hadm_ids)}

        hadm_ids = sorted(int(h) for h in note_map.keys())
        if self.chunk_pooling == "mean":
            aggregate = np.zeros((len(hadm_ids), self.hidden_dim), dtype=np.float32)
        else:
            aggregate = np.full((len(hadm_ids), self.hidden_dim), -np.inf, dtype=np.float32)
        counts = np.zeros((len(hadm_ids),), dtype=np.int64)

        pending_inputs = []
        pending_rows = []
        total_chunks = 0
        for row_idx, hadm_id in enumerate(hadm_ids):
            chunks = self._chunk_text(note_map.get(hadm_id, ""))
            total_chunks += len(chunks)
            for chunk in chunks:
                pending_inputs.append(chunk)
                pending_rows.append(row_idx)

        self._log(
            f"Encoding visit notes | unique_hadm={len(hadm_ids)} | total_chunks={total_chunks} | "
            f"max_length={self.max_length} | overlap={self.chunk_overlap} | pooling={self.chunk_pooling}"
        )

        for start in tqdm(range(0, len(pending_inputs), self.batch_size), desc="Note chunks"):
            batch_inputs = pending_inputs[start : start + self.batch_size]
            batch_rows = pending_rows[start : start + self.batch_size]
            input_ids = torch.tensor([x["input_ids"] for x in batch_inputs], dtype=torch.long, device=self.device)
            attention_mask = torch.tensor([x["attention_mask"] for x in batch_inputs], dtype=torch.long, device=self.device)
            with torch.no_grad():
                batch_emb = self._encode_chunk_batch(input_ids, attention_mask).cpu().numpy().astype(np.float32)
            for emb, row_idx in zip(batch_emb, batch_rows):
                if self.chunk_pooling == "mean":
                    aggregate[row_idx] += emb
                else:
                    aggregate[row_idx] = np.maximum(aggregate[row_idx], emb)
                counts[row_idx] += 1

        embeddings = np.zeros((len(hadm_ids), self.hidden_dim), dtype=np.float32)
        valid = counts > 0
        if self.chunk_pooling == "mean":
            embeddings[valid] = aggregate[valid] / counts[valid, None]
        else:
            embeddings[valid] = aggregate[valid]
            embeddings[~valid] = 0.0

        if self.normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.clip(norms, a_min=1e-8, a_max=None)
            embeddings = embeddings / norms

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, hadm_id=np.asarray(hadm_ids, dtype=np.int64), embeddings=embeddings)
            meta = {
                "cache_key": self.cache_key(),
                "text_type": self.text_type,
                "hidden_dim": self.hidden_dim,
                "max_length": self.max_length,
                "chunk_overlap": self.chunk_overlap,
                "chunk_pooling": self.chunk_pooling,
                "n_hadm": len(hadm_ids),
                "total_chunks": int(total_chunks),
            }
            cache_path.with_suffix('.json').write_text(json.dumps(meta, indent=2))
            self._log(f"Saved note embedding cache: {cache_path}")

        return {int(h): embeddings[i] for i, h in enumerate(hadm_ids)}
