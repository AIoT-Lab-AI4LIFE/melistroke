"""Cache admission-note representations for the multimodal arm.

Run once per encoder, before `run_stroke_outcome.py`. This is where the GPU work lives:
encoding 967 notes takes seconds, and lifting it out of cross-validation keeps the 25
outer folds from re-encoding the same corpus 25 times.

Caching the frozen encoder's output over the whole cohort is not leakage. A pretrained
encoder never sees a label, so its states are a fixed transform of the text -- the same
vector no matter which fold an admission lands in. Only the supervised parts (imputation,
scaling, the fusion head) are fitted inside the fold.

Two artefacts per encoder, because the two fine-tuning modes need different inputs:
  token_states.npy   frozen path: the encoder's last hidden states, float16
  input_ids.npy      LoRA path: token ids, re-encoded each step as the adapters train

Usage:
  python tools/build_text_embeddings.py --encoder e5
  python tools/build_text_embeddings.py --encoder phobert --segmentation underthesea
  python tools/build_text_embeddings.py --all --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stroke_outcome.text import (  # noqa: E402
    ENCODERS,
    default_segmentation,
    encode_corpus,
    encoder_spec,
    prepare_texts,
    save_cache,
    tokenize_corpus,
)

TEXT_COLUMN = "text_admission"
KEY_COLUMN = "treatment_code"


def load_notes(notes_csv: Path) -> tuple[list[str], list[str]]:
    notes = pd.read_csv(notes_csv, dtype={KEY_COLUMN: str})
    for column in (KEY_COLUMN, TEXT_COLUMN):
        if column not in notes.columns:
            raise SystemExit(f"{notes_csv} has no '{column}' column.")
    notes = notes.sort_values(KEY_COLUMN).reset_index(drop=True)
    texts = notes[TEXT_COLUMN].fillna("").astype(str).tolist()
    return notes[KEY_COLUMN].tolist(), texts


def build_one(
    encoder_key: str,
    keys: list[str],
    texts: list[str],
    out_root: Path,
    segmentation: str | None,
    device: str,
    batch_size: int,
    modes: set[str],
) -> dict:
    spec = encoder_spec(encoder_key)
    segmentation = segmentation or default_segmentation(spec)

    print(f"\n[{encoder_key}] {spec.hf_id}")
    print(f"  segmentation : {segmentation}"
          f"{'  (required by this encoder)' if spec.requires_segmentation else ''}")
    prepared = prepare_texts(texts, spec, segmentation)
    print(f"  notes        : {len(prepared)}")

    states = None
    if "freeze" in modes:
        print(f"  encoding on {device} ...", flush=True)
        states, mask = encode_corpus(prepared, spec, device=device, batch_size=batch_size)
        print(f"  token states : {states.shape} {states.dtype}"
              f"  ({states.nbytes / 1e6:.0f} MB)")
    else:
        _, mask = tokenize_corpus(prepared, spec)

    input_ids = None
    if "lora" in modes:
        input_ids, mask = tokenize_corpus(prepared, spec)
        print(f"  input ids    : {input_ids.shape}")

    out = save_cache(out_root, encoder_key, keys, states, mask, input_ids)
    coverage = float(mask.sum(axis=1).mean())
    print(f"  mean tokens  : {coverage:.0f} / {spec.max_length}")
    print(f"  wrote        -> {out}/")

    meta = {
        "encoder": encoder_key,
        "hf_id": spec.hf_id,
        "segmentation": segmentation,
        "max_length": spec.max_length,
        "prefix": spec.prefix,
        "n_notes": len(prepared),
        "modes": sorted(modes),
        "mean_tokens": round(coverage, 1),
        "hidden_size": int(states.shape[-1]) if states is not None else None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--notes", type=Path, default=Path("data/stroke_outcome/notes.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/stroke_outcome/text"))
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default=None)
    parser.add_argument("--all", action="store_true", help="Build every registered encoder.")
    parser.add_argument(
        "--segmentation",
        choices=["underthesea", "vncorenlp", "none"],
        default=None,
        help="Defaults to what the encoder needs: underthesea for PhoBERT-family, none for e5.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["freeze", "lora"],
        default=["freeze", "lora"],
        help="freeze caches token states; lora caches token ids. Both by default.",
    )
    parser.add_argument("--list", action="store_true", help="List encoders and exit.")
    args = parser.parse_args()

    if args.list:
        print("Encoders:")
        for key, spec in ENCODERS.items():
            need = "word-segmented" if spec.requires_segmentation else "raw text"
            print(f"  {key:<14} {spec.hf_id:<42} input: {need}")
        return

    if not args.encoder and not args.all:
        raise SystemExit("Pass --encoder <key> or --all (see --list).")

    keys, texts = load_notes(args.notes)
    selected = sorted(ENCODERS) if args.all else [args.encoder]

    built = []
    for key in selected:
        built.append(
            build_one(
                encoder_key=key,
                keys=keys,
                texts=texts,
                out_root=args.out_dir,
                segmentation=args.segmentation,
                device=args.device,
                batch_size=args.batch_size,
                modes=set(args.modes),
            )
        )

    print(f"\nBuilt {len(built)} encoder cache(s) under {args.out_dir}/")
    for meta in built:
        print(f"  {meta['encoder']:<14} hidden={meta['hidden_size']}  "
              f"mean_tokens={meta['mean_tokens']}  segmentation={meta['segmentation']}")


if __name__ == "__main__":
    main()
