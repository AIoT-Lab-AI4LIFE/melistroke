"""Pre-compute Clinical-Longformer hidden states for visit notes.

Runs the (frozen) note encoder once over every visit-level note in the dataset
and caches `(input_ids, attention_mask, last_hidden_state[fp16])` to disk so
training can skip the heavy Longformer forward each epoch.

Designed for the carer benchmark on full MIMIC-IV (~100k patients).

Cache layout:
  <cache_dir>/<sha256(text + max_tokens)[:24]>.pt

Each .pt holds:
  {"input_ids": LongTensor(S),
   "attention_mask": LongTensor(S),
   "last_hidden_state": HalfTensor(S, H)}

Usage:
  python tools/precompute_note_embeddings.py \\
      --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \\
      --cache-dir cache/longformer_note_hidden \\
      --max-note-tokens 384

The training pipeline does NOT yet read this cache — this script ships ahead of
the dataset/model integration so the cache can be filled in parallel while
implementation lands. To wire it in, set `data.note_cache_dir` in the config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def hash_text(text: str, max_tokens: int) -> str:
    digest = hashlib.sha256()
    digest.update(text.encode("utf-8", errors="ignore"))
    digest.update(f"|{max_tokens}".encode("ascii"))
    return digest.hexdigest()[:24]


def iter_visit_note_texts(jsonl_path: Path):
    """Yield (visit_id, note_text) for every non-empty visit note in the jsonl."""
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for visit in rec.get("input_visits", []):
                vid = visit.get("visit_id")
                notes = visit.get("notes") or {}
                if not isinstance(notes, dict):
                    continue
                parts = []
                for source in ("discharge", "radiology"):
                    raw = str(notes.get(source) or "").strip()
                    if raw:
                        parts.append(f"[{source}]\n{raw}")
                text = "\n\n".join(parts).strip()
                if text:
                    yield vid, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--max-note-tokens", type=int, default=384)
    parser.add_argument("--char-budget", type=int, default=2000,
                        help="Cap each note at this many characters before tokenization.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0,
                        help="Process at most N notes (0 = all). Useful for sanity runs.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg.get("data", {})
    jsonl_path = Path(data_cfg["patients_jsonl"])
    if not jsonl_path.is_absolute():
        jsonl_path = Path.cwd() / jsonl_path
    longformer_name = cfg.get("model", {}).get(
        "clinical_longformer",
        next(iter(cfg.get("experiments", {}).values()))
        .get("model", {})
        .get("clinical_longformer", "yikuan8/Clinical-Longformer"),
    )

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[precompute] jsonl       = {jsonl_path}")
    print(f"[precompute] longformer  = {longformer_name}")
    print(f"[precompute] cache_dir   = {cache_dir}")
    print(f"[precompute] max_tokens  = {args.max_note_tokens}")

    tokenizer = AutoTokenizer.from_pretrained(longformer_name)
    model = AutoModel.from_pretrained(longformer_name).eval()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device)

    # First pass: collect unique (hash, text) pairs.
    seen: dict[str, str] = {}
    skipped = 0
    for visit_id, text in iter_visit_note_texts(jsonl_path):
        if args.char_budget and args.char_budget > 0:
            text = text[: args.char_budget].rstrip()
        key = hash_text(text, args.max_note_tokens)
        cache_path = cache_dir / f"{key}.pt"
        if cache_path.exists():
            skipped += 1
            continue
        seen[key] = text
        if args.limit and len(seen) >= args.limit:
            break
    print(f"[precompute] unique new notes to encode = {len(seen)} (skipped existing = {skipped})")

    # Second pass: encode in batches.
    keys = list(seen.keys())
    pbar = tqdm(total=len(keys), desc="encoding")
    for i in range(0, len(keys), args.batch_size):
        chunk_keys = keys[i : i + args.batch_size]
        chunk_texts = [seen[k] for k in chunk_keys]
        enc = tokenizer(
            chunk_texts,
            padding=True,
            truncation=True,
            max_length=args.max_note_tokens,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state.detach().to("cpu").to(torch.float16)
        ids_cpu = input_ids.detach().to("cpu")
        mask_cpu = attention_mask.detach().to("cpu")
        for j, key in enumerate(chunk_keys):
            torch.save(
                {
                    "input_ids": ids_cpu[j],
                    "attention_mask": mask_cpu[j],
                    "last_hidden_state": hidden[j],
                },
                cache_dir / f"{key}.pt",
            )
        pbar.update(len(chunk_keys))
    pbar.close()
    print(f"[precompute] done. cache size = {sum(1 for _ in cache_dir.glob('*.pt'))} entries")


if __name__ == "__main__":
    main()
