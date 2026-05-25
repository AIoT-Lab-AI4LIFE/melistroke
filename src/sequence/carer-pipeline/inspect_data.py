"""
inspect_data.py — Sanity-check *_with_docs.jsonl after step02

Prints a readable report to stdout AND saves it to a file.

Usage
-----
  # Default: 5 random patients from train_with_docs.jsonl
  python inspect_data.py

  # Pick specific patient IDs
  python inspect_data.py --patients 1234 5678

  # More samples, custom output file
  python inspect_data.py --n 10 --out my_report.txt

  # Only show retrieval results (compact)
  python inspect_data.py --retrieval-only

  # Show longer doc text (default 400 chars)
  python inspect_data.py --doc-chars 800

  # Cross-check against MIMIC-III raw data
  python inspect_data.py --mimic data/mimic3_raw

  # Dataset-level stats only
  python inspect_data.py --stats
"""

import argparse
import json
import os
import random
import re
import sys
import textwrap
from pathlib import Path


# ── small helpers ─────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def hr(char: str = "─", width: int = 100) -> str:
    return char * width


def wrap(text: str, width: int = 96, indent: str = "    ") -> list:
    """Word-wrap text and return list of indented lines."""
    if not text:
        return []
    return textwrap.wrap(str(text), width=width,
                         initial_indent=indent, subsequent_indent=indent)


def _words(s: str) -> set:
    return set(re.findall(r"[a-z]+", s.lower()))


def relevance_flag(query: str, disease_name: str) -> str:
    """Return empty string if query/doc share content words, else ' ⚠'."""
    STOP = {"the","a","an","of","in","and","or","with","by","to","is","are",
            "was","for","not","due","other","unspecified","nos","nec","site",
            "type","high","low","disease","disorder","syndrome","condition"}
    qw = _words(query) - STOP
    dw = _words(disease_name) - STOP
    if not qw or not dw:
        return ""
    return "" if qw & dw else " ⚠"


# ── per-item query reconstruction (mirrors step02 logic) ─────────────────────

def get_retrieval_queries(visit: dict) -> tuple:
    """Return (icd_queries, lab_queries) exactly as step02 builds them."""
    icd_queries = [n.strip() for n in visit.get("icd9_names", []) if n.strip()]
    lab_queries = []
    for lab in visit.get("lab_values", []):
        if lab.get("flag", "normal") == "normal":
            continue
        raw = lab.get("verbalized", "").strip()
        if not raw:
            continue
        q = re.split(r",\s*[\d]", raw)[0].strip()
        if q:
            lab_queries.append(q)
    return icd_queries, lab_queries


# ── MIMIC cross-check (optional) ─────────────────────────────────────────────

def load_mimic_index(mimic_dir: str) -> dict:
    import pandas as pd
    index = {}
    adm_path  = os.path.join(mimic_dir, "ADMISSIONS.csv")
    diag_path = os.path.join(mimic_dir, "DIAGNOSES_ICD.csv")
    adm_df = diag_df = None
    if os.path.exists(adm_path):
        adm_df = pd.read_csv(adm_path, low_memory=False)
        adm_df.columns = adm_df.columns.str.upper()
    if os.path.exists(diag_path):
        diag_df = pd.read_csv(diag_path, low_memory=False)
        diag_df.columns = diag_df.columns.str.upper()
    if adm_df is None and diag_df is None:
        print(f"  WARNING: no ADMISSIONS.csv or DIAGNOSES_ICD.csv in {mimic_dir}")
        return index
    sids = set()
    if adm_df  is not None: sids |= set(adm_df["SUBJECT_ID"].unique())
    if diag_df is not None: sids |= set(diag_df["SUBJECT_ID"].unique())
    for sid in sids:
        entry = {}
        if adm_df  is not None:
            entry["admissions"] = adm_df[adm_df["SUBJECT_ID"]==sid].to_dict("records")
        if diag_df is not None:
            entry["diagnoses"]  = diag_df[diag_df["SUBJECT_ID"]==sid].to_dict("records")
        index[int(sid)] = entry
    return index


def format_mimic_crosscheck(pid: int, mimic_index: dict) -> list:
    lines = []
    entry = mimic_index.get(pid)
    if not entry:
        lines.append(f"  [MIMIC] No record for SUBJECT_ID={pid}")
        return lines
    adms = entry.get("admissions", [])
    lines.append(f"  [MIMIC] {len(adms)} admissions:")
    for a in adms[:8]:
        lines.append(f"      HADM_ID={a.get('HADM_ID','?')}  "
                     f"admit={a.get('ADMITTIME','?')}  "
                     f"type={a.get('ADMISSION_TYPE','?')}")
    diags = entry.get("diagnoses", [])
    lines.append(f"  [MIMIC] {len(diags)} diagnosis rows (first 20):")
    for d in diags[:20]:
        lines.append(f"      HADM_ID={d.get('HADM_ID','?')}  "
                     f"seq={d.get('SEQ_NUM','?')}  ICD9={d.get('ICD9_CODE','?')}")
    return lines


# ── retrieval quality summary for one visit ───────────────────────────────────

def retrieval_summary(visit: dict) -> list:
    by_query = visit.get("retrieval_by_query", [])
    pooled   = visit.get("retrieved_docs", [])
    if not by_query:
        return [f"  Retrieval  (no per-query breakdown stored)  {len(pooled)} docs"]
    n_hits  = sum(1 for e in by_query if e.get("docs"))
    n_empty = len(by_query) - n_hits
    scores  = [d["similarity"] for e in by_query for d in e.get("docs", [])]
    avg     = f"{sum(scores)/len(scores):.3f}" if scores else "n/a"
    lines   = [
        f"  Retrieval  {len(by_query)} queries → "
        f"{n_hits} with results, {n_empty} empty  |  "
        f"avg score {avg}  |  {len(pooled)} docs after pool+dedup"
    ]
    if n_empty:
        empty_qs = [e["query"] for e in by_query if not e.get("docs")]
        lines.append("    Empty: " + "; ".join(empty_qs[:6])
                     + (" ..." if len(empty_qs) > 6 else ""))
    return lines


# ── dataset-level stats ───────────────────────────────────────────────────────

def dataset_stats(records: list) -> list:
    total_visits   = sum(len(r.get("input_visits", [])) for r in records)
    doc_counts     = []
    empty_visits   = 0
    for r in records:
        for v in r.get("input_visits", []):
            n = len(v.get("retrieved_docs", []))
            doc_counts.append(n)
            if n == 0:
                empty_visits += 1
    avg = sum(doc_counts) / len(doc_counts) if doc_counts else 0
    return [
        f"  Patients         : {len(records)}",
        f"  Visits           : {total_visits}",
        f"  Docs/visit (avg) : {avg:.2f}",
        f"  Visits with 0 docs : {empty_visits} "
        f"({100*empty_visits/max(total_visits,1):.1f}%)",
    ]


# ── format a single patient ───────────────────────────────────────────────────

def format_patient(rec: dict, doc_chars: int, retrieval_only: bool,
                   mimic_index: dict) -> list:
    lines = []
    pid    = rec.get("patient_id", "?")
    visits = rec.get("input_visits", [])
    label  = rec.get("label", {})

    lines.append(hr("="))
    lines.append(f"  PATIENT  {pid}   ({len(visits)} input visits)")

    if label:
        codes = label.get("diagnosis_codes", [])
        lines.append(f"  LABEL    {len(codes)} next-visit codes: "
                     + ", ".join(codes[:10])
                     + (" ..." if len(codes) > 10 else ""))

    if mimic_index:
        lines += format_mimic_crosscheck(pid, mimic_index)

    # ── compact retrieval-only mode ───────────────────────────────────────────
    if retrieval_only:
        lines.append("")
        for i, visit in enumerate(visits):
            icd_qs, lab_qs = get_retrieval_queries(visit)
            by_query = visit.get("retrieval_by_query", [])
            pooled   = visit.get("retrieved_docs", [])
            lines.append(hr("."))
            lines.append(f"  Visit {i+1}   "
                         f"{len(icd_qs)} ICD + {len(lab_qs)} lab queries  →  "
                         f"{len(pooled)} pooled docs")
            lines += retrieval_summary(visit)
            if by_query:
                for entry in by_query:
                    q     = entry.get("query", "?")
                    qdocs = entry.get("docs", [])
                    if qdocs:
                        lines.append(f"    Q | {q}")
                        for doc in qdocs:
                            name  = doc.get("disease_name", "?")
                            score = doc.get("similarity", 0)
                            flag  = relevance_flag(q, name)
                            lines.append(f"        {score:.3f}  {name}{flag}")
                    else:
                        lines.append(f"    Q | {q}   (no results)")
                lines.append(f"    ── pooled+deduped ──")
                for doc in pooled:
                    lines.append(f"      {doc.get('similarity',0):.3f}  "
                                 f"{doc.get('disease_name','?')}")
            else:
                for doc in pooled:
                    lines.append(f"    {doc.get('similarity',0):.3f}  "
                                 f"{doc.get('disease_name','?')}")
        return lines

    # ── full detail mode ──────────────────────────────────────────────────────
    for i, visit in enumerate(visits):
        lines.append("")
        lines.append(hr("-"))
        lines.append(f"  VISIT {i+1}")
        lines.append(hr("."))

        demo = visit.get("demographics", {})
        lines.append(f"  Demographics : age={demo.get('age','?')}  "
                     f"gender={demo.get('gender','?')}  "
                     f"race={demo.get('race','?')}")

        codes = visit.get("icd9_codes", [])
        names = visit.get("icd9_names", [])
        lines.append(f"  ICD-9 ({len(codes)})  — each name → one retrieval query:")
        for code, name in zip(codes[:15], names[:15]):
            lines.append(f"    {code:<8}  {name}")
        if len(codes) > 15:
            lines.append(f"    ... and {len(codes)-15} more")

        labs = visit.get("lab_values", [])
        if labs:
            abnormal = [l for l in labs if l.get("flag", "normal") != "normal"]
            normal   = [l for l in labs if l.get("flag", "normal") == "normal"]
            lines.append(f"  Labs ({len(labs)})  —  "
                         f"{len(abnormal)} abnormal queried, {len(normal)} normal skipped:")
            for lab in abnormal[:10]:
                raw     = lab.get("verbalized", "")
                cleaned = re.split(r",\s*[\d]", raw)[0].strip() if raw else ""
                suffix  = f"  → query: '{cleaned}'" if cleaned != raw else ""
                lines.append(f"    [Q] {raw}{suffix}")
            if len(abnormal) > 10:
                lines.append(f"    ... and {len(abnormal)-10} more")
            if normal:
                lines.append("    Normal (skipped): "
                             + ", ".join(l.get("name","?") for l in normal[:8])
                             + (" ..." if len(normal) > 8 else ""))

        note = visit.get("clinical_notes", "")
        if note:
            lines.append(f"  Clinical note ({len(note)} chars, LLM prompt only):")
            lines += wrap(note[:300] + ("..." if len(note) > 300 else ""), indent="    ")

        vq = visit.get("verbalized_query", "")
        if vq:
            lines.append(f"  Verbalized query ({len(vq)} chars, step03 GPT input):")
            lines += wrap(vq[:400] + ("..." if len(vq) > 400 else ""), indent="    ")

        lines.append("")
        lines += retrieval_summary(visit)

        by_query = visit.get("retrieval_by_query", [])
        pooled   = visit.get("retrieved_docs", [])

        if by_query:
            lines.append("")
            lines.append("  Per-query results:")
            for entry in by_query:
                q     = entry.get("query", "?")
                qdocs = entry.get("docs", [])
                if qdocs:
                    lines.append(f"    Q | {q}")
                    for doc in qdocs:
                        name  = doc.get("disease_name", "?")
                        score = doc.get("similarity", 0)
                        flag  = relevance_flag(q, name)
                        lines.append(f"      → {score:.3f}  {name}{flag}")
                else:
                    lines.append(f"    Q | {q}   (no results)")

        lines.append("")
        if pooled:
            lines.append(f"  Final docs after pool+dedup ({len(pooled)}):")
            for j, doc in enumerate(pooled):
                score = doc.get("similarity", 0)
                name  = doc.get("disease_name", "?")
                text  = doc.get("text", "")
                lines.append("")
                lines.append(f"  [{j+1:2d}]  {score:.3f}  {name}")
                if text:
                    preview = text[:doc_chars]
                    suffix  = f" ... [{len(text)} chars]" if len(text) > doc_chars else ""
                    lines += wrap(preview + suffix, indent="       ")
        else:
            lines.append("  No retrieved docs.")

    return lines


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Inspect *_with_docs.jsonl")
    parser.add_argument("--input",    default=None)
    parser.add_argument("--config",   default="config.yaml")
    parser.add_argument("--patients", nargs="+", type=int, default=None)
    parser.add_argument("--n",        type=int, default=5)
    parser.add_argument("--out",      default=None)
    parser.add_argument("--doc-chars", type=int, default=400,
                        help="Max chars of retrieved doc text (default 400)")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--stats",    action="store_true",
                        help="Print dataset-level stats and exit")
    parser.add_argument("--mimic",    default=None)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    input_path = args.input
    out_path   = args.out
    if input_path is None or out_path is None:
        try:
            import yaml
            with open(args.config) as f:
                cfg = yaml.safe_load(f)
            out_dir = cfg["paths"]["output"]
        except Exception:
            out_dir = "data/output"
        if input_path is None:
            input_path = os.path.join(out_dir, "train_with_docs.jsonl")
        if out_path is None:
            out_path = os.path.join(out_dir, "inspection_report.txt")

    if not os.path.exists(input_path):
        print(f"ERROR: not found: {input_path}")
        sys.exit(1)

    print(f"Loading {input_path} ...")
    records = load_jsonl(input_path)
    print(f"  {len(records)} patients")

    if args.stats:
        print()
        for line in dataset_stats(records):
            print(line)
        return

    if args.patients:
        pid_set  = set(args.patients)
        selected = [r for r in records if r.get("patient_id") in pid_set]
        missing  = pid_set - {r["patient_id"] for r in selected}
        if missing:
            print(f"  WARNING: not found: {sorted(missing)}")
    else:
        random.seed(args.seed)
        selected = random.sample(records, min(args.n, len(records)))
        print(f"  Sampled {len(selected)} (seed={args.seed})")

    mimic_index = {}
    if args.mimic:
        print(f"Loading MIMIC index ...")
        mimic_index = load_mimic_index(args.mimic)
        print(f"  {len(mimic_index)} subjects")

    all_lines = []
    all_lines.append(hr("═"))
    all_lines.append("  CARER DATA INSPECTION REPORT")
    all_lines.append(f"  Source  : {input_path}")
    all_lines.append(f"  Total   : {len(records)} patients  |  Showing: {len(selected)}")
    all_lines.append("")
    all_lines += dataset_stats(records)
    if args.mimic:
        all_lines.append(f"  MIMIC   : {args.mimic}")
    all_lines.append(hr("═"))

    for rec in selected:
        all_lines += format_patient(rec,
                                    doc_chars=args.doc_chars,
                                    retrieval_only=args.retrieval_only,
                                    mimic_index=mimic_index)
        all_lines.append("")

    output_text = "\n".join(all_lines)
    print()
    print(output_text)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(output_text + "\n")
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()