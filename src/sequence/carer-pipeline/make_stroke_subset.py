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
    codes = record.get("label_visit", {}).get("icd9_codes", [])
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
            # Fallback for unversioned codes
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


def stratified_sample(records, n, rng):
    if n <= 0 or not records:
        return []
    if n >= len(records):
        out = list(records)
        rng.shuffle(out)
        return out

    pos = [r for r in records if r.get("labels", {}).get("stroke", 0) == 1]
    neg = [r for r in records if r.get("labels", {}).get("stroke", 0) == 0]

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


def write_jsonl(path: Path, records):
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def summarize(records):
    n = len(records)
    pos = sum(r.get("labels", {}).get("stroke", 0) for r in records)
    return {"n": n, "positives": pos, "positive_rate": round(pos / n, 4) if n else 0.0}


def main():
    ap = argparse.ArgumentParser(description="Create a small CARER subset for binary stroke pilot")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--subset_output", default="data/carer_mimiciv_stroke_subset")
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

    split_specs = {
        "train": args.train_size,
        "val": args.val_size,
        "test": args.test_size,
    }

    combined_plain = []
    combined_docs = []
    split_ids = {}
    summary = {}

    for split, size in split_specs.items():
        src = source_dir / f"{split}_with_docs.jsonl"
        records = load_jsonl(src)
        sampled = stratified_sample(records, size, rng)
        for rec in sampled:
            rec["subset_split"] = split
        write_jsonl(subset_dir / f"{split}.jsonl", sampled)
        write_jsonl(subset_dir / f"{split}_with_docs.jsonl", sampled)
        combined_plain.extend(sampled)
        combined_docs.extend(sampled)
        split_ids[split] = [rec["patient_id"] for rec in sampled]
        summary[split] = summarize(sampled)

    write_jsonl(subset_dir / "patients.jsonl", combined_plain)
    write_jsonl(subset_dir / "patients_with_docs.jsonl", combined_docs)
    with (subset_dir / "split.json").open("w") as f:
        json.dump(split_ids, f, indent=2)
    with (subset_dir / "subset_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    for meta_name in ["icd9_vocab.json", "lab_stats.json"]:
        src = source_dir / meta_name
        if src.exists():
            shutil.copy2(src, subset_dir / meta_name)

    subset_cfg = json.loads(json.dumps(cfg))
    subset_cfg["paths"]["output"] = str(subset_dir)
    subset_cfg["paths"]["checkpoints"] = "checkpoints/carer_mimiciv_stroke_subset"
    subset_cfg["training"]["task"] = "stroke"
    with (subset_dir / "config_stroke_subset.yaml").open("w") as f:
        yaml.safe_dump(subset_cfg, f, sort_keys=False)

    print(f"Subset written to {subset_dir}")
    for split in ["train", "val", "test"]:
        s = summary[split]
        print(f"  {split}: n={s['n']} positives={s['positives']} pos_rate={s['positive_rate']}")
    print(f"Config: {subset_dir / 'config_stroke_subset.yaml'}")


if __name__ == "__main__":
    main()
