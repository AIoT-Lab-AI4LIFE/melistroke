import argparse
import json
import random
import shutil
from pathlib import Path

import yaml


def normalize_icd(code: str) -> str:
    return str(code).strip().upper().replace(" ", "")


def split_versioned_code(code: str):
    code = normalize_icd(code)
    if ":" in code:
        prefix, raw = code.split(":", 1)
        if prefix in {"9", "10"}:
            return int(prefix), raw
    return None, code


def is_hemo_icd10(code: str) -> bool:
    return code.startswith(("I60", "I61", "I62"))


def is_isch_icd10(code: str) -> bool:
    return code.startswith("I63")


def is_i64(code: str) -> bool:
    return code.startswith("I64")


def is_hemo_icd9(code: str) -> bool:
    c = code.replace(".", "")
    return c.startswith(("430", "431", "432"))


def is_isch_icd9(code: str) -> bool:
    c = code.replace(".", "")
    if c.startswith(("433", "434")):
        return c.endswith("1")
    return c.startswith("436")


def infer_stroke_label(record: dict):
    existing = record.get("labels", {}).get("stroke")
    if existing is not None:
        return int(existing)

    codes = record.get("label_visit", {}).get("icd9_codes", [])
    if not codes:
        codes = [
            rec.get("code", "")
            for rec in record.get("label_visit", {}).get("diagnoses_icd", [])
            if rec.get("code")
        ]
    has_hemo = False
    has_isch = False
    has_i64 = False
    for code in codes:
        ver, raw = split_versioned_code(code)
        if ver == 10:
            if is_i64(raw):
                has_i64 = True
            elif is_hemo_icd10(raw):
                has_hemo = True
            elif is_isch_icd10(raw):
                has_isch = True
        elif ver == 9:
            if is_hemo_icd9(raw):
                has_hemo = True
            elif is_isch_icd9(raw):
                has_isch = True
        else:
            if raw.startswith("I"):
                if is_i64(raw):
                    has_i64 = True
                elif is_hemo_icd10(raw):
                    has_hemo = True
                elif is_isch_icd10(raw):
                    has_isch = True
            else:
                if is_hemo_icd9(raw):
                    has_hemo = True
                elif is_isch_icd9(raw):
                    has_isch = True

    if has_hemo or has_isch:
        return 1
    if has_i64:
        return None
    return 0


def load_jsonl(path: Path):
    records = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            label = infer_stroke_label(rec)
            if label is None:
                continue
            rec.setdefault("labels", {})["stroke"] = int(label)
            records.append(rec)
    return records


def split_by_label(records):
    pos = [r for r in records if r.get("labels", {}).get("stroke", 0) == 1]
    neg = [r for r in records if r.get("labels", {}).get("stroke", 0) == 0]
    return pos, neg


def stratified_sample(records, n, rng):
    if n <= 0 or not records:
        return []
    if n >= len(records):
        out = list(records)
        rng.shuffle(out)
        return out

    pos, neg = split_by_label(records)
    if not pos or not neg:
        out = list(records)
        rng.shuffle(out)
        return out[:n]

    pos_rate = len(pos) / len(records)
    n_pos = int(round(n * pos_rate))
    n_pos = max(1, min(len(pos) - 1 if len(pos) > 1 and n > 1 else len(pos), n_pos))
    n_neg = n - n_pos
    if n_neg <= 0:
        n_neg = 1
        n_pos = n - 1
    if n_neg > len(neg):
        n_neg = len(neg)
        n_pos = n - n_neg
    if n_pos > len(pos):
        n_pos = len(pos)
        n_neg = n - n_pos

    sample = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(sample)
    return sample


def balanced_binary_sample(records, rng, negative_ratio=1.0):
    pos, neg = split_by_label(records)
    if not pos:
        return []

    n_neg = min(len(neg), int(round(len(pos) * negative_ratio)))
    sampled = list(pos)
    if n_neg > 0:
        sampled.extend(rng.sample(neg, n_neg))
    rng.shuffle(sampled)
    return sampled


def sample_records(records, split, args, rng):
    if args.sampling_mode == "balanced_binary":
        sampled = balanced_binary_sample(records, rng, negative_ratio=args.negative_ratio)
    else:
        size = {
            "train": args.train_size,
            "val": args.val_size,
            "test": args.test_size,
        }[split]
        sampled = stratified_sample(records, size, rng)
    return sampled


def write_jsonl(path: Path, records):
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def summarize(records):
    n = len(records)
    pos = sum(r.get("labels", {}).get("stroke", 0) for r in records)
    neg = n - pos
    return {
        "n": n,
        "positives": pos,
        "negatives": neg,
        "positive_rate": round(pos / n, 4) if n else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Create a CARER subset for binary stroke experiments")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--subset_output", default="data/stroke_prediction_standard/balanced_binary")
    ap.add_argument(
        "--sampling_mode",
        choices=["stratified_size", "balanced_binary"],
        default="stratified_size",
        help="stratified_size: sample the requested split sizes; balanced_binary: keep all positives and sample negatives by ratio",
    )
    ap.add_argument("--negative_ratio", type=float, default=1.0,
                    help="Only used when sampling_mode=balanced_binary. negative_count = round(positive_count * negative_ratio)")
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--val_size", type=int, default=128)
    ap.add_argument("--test_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    source_dir = Path(cfg["paths"]["output"])
    subset_dir = Path(args.subset_output)
    subset_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    combined_plain = []
    combined_docs = []
    split_ids = {}
    summary = {
        "sampling_mode": args.sampling_mode,
        "negative_ratio": args.negative_ratio if args.sampling_mode == "balanced_binary" else None,
    }

    for split in ["train", "val", "test"]:
        src_plain = source_dir / f"{split}.jsonl"
        src_docs = source_dir / f"{split}_with_docs.jsonl"
        plain_records = load_jsonl(src_plain)
        docs_records = load_jsonl(src_docs) if src_docs.exists() else []

        source_summary = summarize(plain_records)
        sampled_plain = sample_records(plain_records, split, args, rng)
        sampled_ids = {rec["patient_id"] for rec in sampled_plain}
        docs_by_id = {rec["patient_id"]: rec for rec in docs_records}
        sampled_docs = [docs_by_id[pid] for pid in [rec["patient_id"] for rec in sampled_plain] if pid in docs_by_id]

        for rec in sampled_plain:
            rec["subset_split"] = split
        for rec in sampled_docs:
            rec["subset_split"] = split

        write_jsonl(subset_dir / f"{split}.jsonl", sampled_plain)
        if sampled_docs:
            write_jsonl(subset_dir / f"{split}_with_docs.jsonl", sampled_docs)

        combined_plain.extend(sampled_plain)
        combined_docs.extend(sampled_docs)
        split_ids[split] = [rec["patient_id"] for rec in sampled_plain]
        summary[split] = {
            "source": source_summary,
            "sampled": summarize(sampled_plain),
        }

    write_jsonl(subset_dir / "patients.jsonl", combined_plain)
    if combined_docs:
        write_jsonl(subset_dir / "patients_with_docs.jsonl", combined_docs)
    with (subset_dir / "split.json").open("w") as f:
        json.dump(split_ids, f, indent=2)
    with (subset_dir / "subset_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    for meta_name in ["icd9_vocab.json", "lab_stats.json", "dataset_manifest.json", "stats.json"]:
        src = source_dir / meta_name
        if src.exists():
            shutil.copy2(src, subset_dir / meta_name)

    subset_cfg = json.loads(json.dumps(cfg))
    subset_cfg["paths"]["output"] = str(subset_dir)
    subset_cfg["paths"]["checkpoints"] = f"checkpoints/{subset_dir.name}"
    subset_cfg["training"]["task"] = "stroke"
    with (subset_dir / "config_stroke_subset.yaml").open("w") as f:
        yaml.safe_dump(subset_cfg, f, sort_keys=False)

    config_name = Path(args.config).name
    with (subset_dir / config_name).open("w") as f:
        yaml.safe_dump(subset_cfg, f, sort_keys=False)

    print(f"Subset written to {subset_dir}")
    print(f"Sampling mode: {args.sampling_mode}")
    if args.sampling_mode == "balanced_binary":
        print(f"Negative ratio: {args.negative_ratio}")
    for split in ["train", "val", "test"]:
        src_s = summary[split]["source"]
        out_s = summary[split]["sampled"]
        print(
            f"  {split}: source_n={src_s['n']} source_pos={src_s['positives']} source_neg={src_s['negatives']}"
            f" -> sampled_n={out_s['n']} sampled_pos={out_s['positives']} sampled_neg={out_s['negatives']}"
            f" pos_rate={out_s['positive_rate']}"
        )
    print(f"Config: {subset_dir / 'config_stroke_subset.yaml'}")


if __name__ == "__main__":
    main()
