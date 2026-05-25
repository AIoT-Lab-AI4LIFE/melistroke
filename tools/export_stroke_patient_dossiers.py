#!/usr/bin/env python3
"""
Export clinician-facing patient dossiers from the balanced CARER stroke subset.

The goal is to create easy-to-review packets that show:
1. Historical structured visits used by the longitudinal models
2. Historical visit notes and retrieved knowledge
3. The held-out target visit and its label
4. Admission-level tabular rows used by the flat tabular/text benchmarks
5. Optional rationale/prompt artifacts used by the CARER pipeline

Typical usage:
  /mnt/disk1/aiotlab/envs/mimiciv/bin/python tools/export_stroke_patient_dossiers.py \
    --sample-size 12 \
    --sample-mode balanced_labels \
    --output-dir results/clinician_review/patient_dossiers
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd


LABEL_NAME_MAP_BINARY = {0: "non_stroke", 1: "stroke"}
LABEL_NAME_MAP_MULTICLASS = {0: "non_stroke", 1: "ischemic", 2: "hemorrhagic"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export clinician-facing stroke patient dossiers.")
    ap.add_argument(
        "--patients-jsonl",
        default="data/carer_mimiciv_stroke_balanced/patients_with_docs.jsonl",
        help="CARER-style benchmark JSONL with input_visits and label_visit.",
    )
    ap.add_argument(
        "--rationales-jsonl",
        default="data/carer_mimiciv_stroke_balanced/rationales.jsonl",
        help="Optional rationale file keyed by patient_id.",
    )
    ap.add_argument(
        "--prompts-jsonl",
        default="data/carer_mimiciv_stroke_balanced/prompts.jsonl",
        help="Optional prompt file keyed by patient_id.",
    )
    ap.add_argument(
        "--tabular-csv",
        default="data/stroke_multimodal_golden.csv",
        help="Admission-level tabular/text benchmark CSV (flat benchmark).",
    )
    ap.add_argument(
        "--visit-csv",
        default="data/stroke_sequential_stroke_oriented_full_admission.csv",
        help="Visit-level sequence CSV used to recover per-admission tabular rows.",
    )
    ap.add_argument(
        "--output-dir",
        default="results/clinician_review/patient_dossiers",
        help="Directory where clinician packets will be written.",
    )
    ap.add_argument(
        "--sample-size",
        type=int,
        default=8,
        help="Number of patient dossiers to export when --patient-id is not given.",
    )
    ap.add_argument(
        "--sample-mode",
        choices=["random", "balanced_labels"],
        default="balanced_labels",
        help="Sampling mode used when --patient-id is not given.",
    )
    ap.add_argument(
        "--split",
        choices=["all", "train", "val", "test"],
        default="all",
        help="Subset split filter applied before sampling.",
    )
    ap.add_argument(
        "--label",
        choices=["all", "0", "1"],
        default="all",
        help="Binary stroke label filter applied before sampling.",
    )
    ap.add_argument(
        "--patient-id",
        type=int,
        action="append",
        default=[],
        help="Explicit patient_id to export. Can be passed multiple times.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dossier sampling.",
    )
    ap.add_argument(
        "--max-note-chars",
        type=int,
        default=2200,
        help="Max characters of note text shown inline in markdown/json preview.",
    )
    ap.add_argument(
        "--max-doc-chars",
        type=int,
        default=700,
        help="Max characters per retrieved document shown inline in markdown/json preview.",
    )
    ap.add_argument(
        "--max-rationale-chars",
        type=int,
        default=3000,
        help="Max characters of rationale shown inline in markdown preview.",
    )
    ap.add_argument(
        "--max-prompt-chars",
        type=int,
        default=3000,
        help="Max characters of prompt text shown inline in markdown preview.",
    )
    return ap.parse_args()


def load_jsonl_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError:
                print(f"[warn] skip malformed JSON at {path}:{line_no}")
    return records


def load_jsonl_map(path: Path, key: str = "patient_id") -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for rec in load_jsonl_records(path):
        value = rec.get(key)
        if value is None:
            continue
        out[str(value)] = rec
    return out


def build_patient_label(record: dict) -> int:
    return int(record.get("labels", {}).get("stroke", 0))


def filter_records(records: list[dict], split: str, label: str) -> list[dict]:
    filtered = []
    for rec in records:
        if split != "all" and str(rec.get("subset_split", "")).lower() != split:
            continue
        stroke_label = build_patient_label(rec)
        if label != "all" and stroke_label != int(label):
            continue
        filtered.append(rec)
    return filtered


def sample_records(
    records: list[dict],
    sample_size: int,
    sample_mode: str,
    seed: int,
) -> list[dict]:
    if sample_size <= 0 or len(records) <= sample_size:
        return list(records)

    rng = random.Random(seed)
    if sample_mode == "random":
        return rng.sample(records, sample_size)

    by_label = {0: [], 1: []}
    for rec in records:
        by_label[build_patient_label(rec)].append(rec)

    target_pos = sample_size // 2
    target_neg = sample_size - target_pos
    selected = []

    for label_value, target_n in [(1, target_pos), (0, target_neg)]:
        bucket = by_label[label_value]
        if not bucket:
            continue
        take_n = min(target_n, len(bucket))
        selected.extend(rng.sample(bucket, take_n))

    if len(selected) < sample_size:
        seen = {int(rec["patient_id"]) for rec in selected}
        remaining = [rec for rec in records if int(rec["patient_id"]) not in seen]
        extra_n = min(sample_size - len(selected), len(remaining))
        selected.extend(rng.sample(remaining, extra_n))

    rng.shuffle(selected)
    return selected[:sample_size]


def to_scalar(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def slim_text(text: str | None, max_chars: int) -> str:
    text = "" if text is None else str(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ..."


def load_hadm_lookup(csv_path: Path, hadm_ids: set[int], usecols: list[str] | None = None) -> dict[int, dict]:
    if not csv_path.exists() or not hadm_ids:
        return {}

    out: dict[int, dict] = {}
    for chunk in pd.read_csv(csv_path, chunksize=25000, low_memory=False, usecols=usecols):
        if "hadm_id" not in chunk.columns:
            raise ValueError(f"{csv_path} does not contain hadm_id.")
        chunk["hadm_id"] = pd.to_numeric(chunk["hadm_id"], errors="coerce")
        matched = chunk[chunk["hadm_id"].isin(hadm_ids)]
        if matched.empty:
            continue
        for row in matched.to_dict(orient="records"):
            hadm_id = int(row["hadm_id"])
            out[hadm_id] = {k: to_scalar(v) for k, v in row.items()}
    return out


def collect_hadm_ids(records: list[dict]) -> set[int]:
    hadm_ids: set[int] = set()
    for rec in records:
        for visit in rec.get("input_visits", []):
            visit_id = visit.get("visit_id")
            if visit_id is not None:
                hadm_ids.add(int(visit_id))
        label_visit = rec.get("label_visit", {})
        visit_id = label_visit.get("visit_id")
        if visit_id is not None:
            hadm_ids.add(int(visit_id))
    return hadm_ids


def summarize_labs(lab_values: list[dict]) -> list[dict]:
    labs = []
    for item in lab_values or []:
        labs.append(
            {
                "name": item.get("name"),
                "value": item.get("value"),
                "z_value": item.get("z_value"),
                "unit": item.get("unit"),
                "flag": item.get("flag"),
                "verbalized": item.get("verbalized"),
            }
        )
    labs.sort(key=lambda x: (str(x.get("name") or ""), str(x.get("flag") or "")))
    return labs


def summarize_retrieved_docs(docs: list[dict], max_doc_chars: int) -> list[dict]:
    out = []
    for idx, doc in enumerate(docs or [], start=1):
        out.append(
            {
                "rank": idx,
                "disease_name": doc.get("disease_name"),
                "similarity": doc.get("similarity"),
                "hit_count": doc.get("hit_count"),
                "text_preview": slim_text(doc.get("text", ""), max_doc_chars),
                "text_full": doc.get("text", ""),
            }
        )
    return out


def visit_overview_row(patient_id: int, role: str, visit_index: int | None, visit: dict) -> dict:
    return {
        "patient_id": patient_id,
        "role": role,
        "visit_index": visit_index,
        "visit_id": visit.get("visit_id"),
        "admit_time": visit.get("admit_time"),
        "discharge_time": visit.get("discharge_time"),
        "n_icd_codes": len(visit.get("icd9_codes", [])),
        "n_labs": len(visit.get("lab_values", [])),
        "note_char_count": len(str(visit.get("clinical_notes", "") or "")),
        "retrieved_doc_count": len(visit.get("retrieved_docs", [])),
    }


def build_visit_packet(visit: dict, visit_lookup_row: dict | None, max_note_chars: int, max_doc_chars: int) -> dict:
    note_text = str(visit.get("clinical_notes", "") or "")
    sequence_visit_row_full = dict(visit_lookup_row or {})
    sequence_visit_row_preview = dict(sequence_visit_row_full)
    if "note_text" in sequence_visit_row_preview:
        sequence_visit_row_preview["note_text_char_count"] = len(
            str(sequence_visit_row_preview.pop("note_text") or "")
        )
    return {
        "visit_id": visit.get("visit_id"),
        "admit_time": visit.get("admit_time"),
        "discharge_time": visit.get("discharge_time"),
        "demographics": dict(visit.get("demographics", {})),
        "icd9_codes": list(visit.get("icd9_codes", [])),
        "icd9_names": list(visit.get("icd9_names", [])),
        "lab_values": summarize_labs(visit.get("lab_values", [])),
        "verbalized_query": visit.get("verbalized_query"),
        "note_char_count": len(note_text),
        "clinical_notes_preview": slim_text(note_text, max_note_chars),
        "clinical_notes_full": note_text,
        "retrieved_docs": summarize_retrieved_docs(visit.get("retrieved_docs", []), max_doc_chars),
        "retrieval_by_query": visit.get("retrieval_by_query"),
        "sequence_visit_row": sequence_visit_row_preview,
        "sequence_visit_row_full": sequence_visit_row_full,
    }


def markdown_key_values(data: dict) -> str:
    lines = []
    for key, value in data.items():
        if value in (None, "", [], {}):
            continue
        lines.append(f"- `{key}`: {value}")
    return "\n".join(lines) if lines else "- None"


def labs_markdown(labs: list[dict]) -> str:
    if not labs:
        return "No configured labs available for this visit."
    lines = ["| lab | value | z | flag | unit |", "| --- | ---: | ---: | --- | --- |"]
    for lab in labs:
        lines.append(
            f"| {lab.get('name','')} | {lab.get('value','')} | {lab.get('z_value','')} | "
            f"{lab.get('flag','')} | {lab.get('unit','')} |"
        )
    return "\n".join(lines)


def docs_markdown(docs: list[dict]) -> str:
    if not docs:
        return "No retrieved docs for this visit."
    lines = []
    for doc in docs:
        lines.append(
            f"- `{doc.get('rank')}` `{doc.get('disease_name')}` | "
            f"similarity={doc.get('similarity')} | hit_count={doc.get('hit_count')}\n"
            f"  Preview: {doc.get('text_preview')}"
        )
    return "\n".join(lines)


def build_packet(
    record: dict,
    tabular_lookup: dict[int, dict],
    visit_lookup: dict[int, dict],
    prompt_map: dict[str, dict],
    rationale_map: dict[str, dict],
    args: argparse.Namespace,
) -> dict:
    patient_id = int(record["patient_id"])
    label = build_patient_label(record)
    prompt_rec = prompt_map.get(str(patient_id))
    rationale_rec = rationale_map.get(str(patient_id))

    input_visits = []
    for idx, visit in enumerate(record.get("input_visits", []), start=1):
        visit_id = int(visit.get("visit_id"))
        input_visits.append(
            build_visit_packet(
                visit=visit,
                visit_lookup_row=visit_lookup.get(visit_id),
                max_note_chars=args.max_note_chars,
                max_doc_chars=args.max_doc_chars,
            )
        )

    label_visit = dict(record.get("label_visit", {}))
    label_visit_id = int(label_visit.get("visit_id")) if label_visit.get("visit_id") is not None else None
    label_visit_packet = build_visit_packet(
        visit=label_visit,
        visit_lookup_row=visit_lookup.get(label_visit_id) if label_visit_id is not None else None,
        max_note_chars=args.max_note_chars,
        max_doc_chars=args.max_doc_chars,
    )

    tabular_target = tabular_lookup.get(label_visit_id, {})

    visit_summary_rows = [
        visit_overview_row(patient_id, "input_visit", idx, visit)
        for idx, visit in enumerate(record.get("input_visits", []), start=1)
    ]
    visit_summary_rows.append(visit_overview_row(patient_id, "label_visit", None, label_visit))

    return {
        "patient_id": patient_id,
        "subset_split": record.get("subset_split"),
        "binary_stroke_label": label,
        "binary_stroke_label_name": LABEL_NAME_MAP_BINARY.get(label, str(label)),
        "history_length": len(record.get("input_visits", [])),
        "labels": record.get("labels", {}),
        "label_visit_id": label_visit_id,
        "label_visit_tabular_row": tabular_target,
        "input_visits": input_visits,
        "label_visit": label_visit_packet,
        "prompt": prompt_rec or {},
        "rationale": rationale_rec or {},
        "visit_summary_rows": visit_summary_rows,
    }


def render_dossier_markdown(packet: dict, args: argparse.Namespace) -> str:
    label_visit_tabular = dict(packet.get("label_visit_tabular_row") or {})
    if "stroke_label" in label_visit_tabular:
        raw = label_visit_tabular.get("stroke_label")
        if raw is not None and not pd.isna(raw):
            label_visit_tabular["stroke_label_name"] = LABEL_NAME_MAP_MULTICLASS.get(int(raw), raw)
    for text_col in ["clinical_text", "rad_text"]:
        if text_col in label_visit_tabular:
            text_val = str(label_visit_tabular.pop(text_col) or "")
            label_visit_tabular[f"{text_col}_char_count"] = len(text_val)
            label_visit_tabular[f"{text_col}_preview"] = slim_text(text_val, args.max_note_chars)

    lines = [
        f"# Patient {packet['patient_id']}",
        "",
        "## Summary",
        f"- `patient_id`: {packet['patient_id']}",
        f"- `subset_split`: {packet.get('subset_split')}",
        f"- `binary_stroke_label`: {packet.get('binary_stroke_label')} ({packet.get('binary_stroke_label_name')})",
        f"- `history_length`: {packet.get('history_length')}",
        f"- `label_visit_id`: {packet.get('label_visit_id')}",
        "",
        "## What This Sample Contributes To",
        "- `Structured sequence / CARER structured branch`: historical ICD diagnoses, selected labs, demographics, time gaps.",
        "- `Sequence note fusion`: historical `clinical_notes` per visit, encoded visit by visit.",
        "- `CARER rationale branch`: generated `rationale_text`; raw notes and retrieved docs influence this branch indirectly via the prompt.",
        "",
        "## Target Visit Row In Flat Tabular/Text Benchmark",
        markdown_key_values(label_visit_tabular),
        "",
        "## Historical Input Visits",
    ]

    for idx, visit in enumerate(packet.get("input_visits", []), start=1):
        lines.extend(
            [
                f"### Input Visit {idx}",
                f"- `visit_id`: {visit.get('visit_id')}",
                f"- `admit_time`: {visit.get('admit_time')}",
                f"- `discharge_time`: {visit.get('discharge_time')}",
                f"- `note_char_count`: {visit.get('note_char_count')}",
                f"- `retrieved_doc_count`: {len(visit.get('retrieved_docs', []))}",
                "",
                "**Demographics**",
                markdown_key_values(visit.get("demographics", {})),
                "",
                "**Diagnoses**",
                f"- `icd9_codes`: {visit.get('icd9_codes')}",
                f"- `icd9_names`: {visit.get('icd9_names')}",
                "",
                "**Labs Used In CARER-Style Sequence Benchmarks**",
                labs_markdown(visit.get("lab_values", [])),
                "",
                "**Clinical Notes Preview**",
                visit.get("clinical_notes_preview") or "No note text.",
                "",
                "**Retrieved Docs Preview**",
                docs_markdown(visit.get("retrieved_docs", [])),
                "",
                "**Matched Visit-Level Sequence CSV Row**",
                markdown_key_values(visit.get("sequence_visit_row", {})),
                "",
            ]
        )

    label_visit = packet.get("label_visit", {})
    lines.extend(
        [
            "## Held-Out Label Visit (Not Model Input)",
            f"- `visit_id`: {label_visit.get('visit_id')}",
            f"- `admit_time`: {label_visit.get('admit_time')}",
            f"- `discharge_time`: {label_visit.get('discharge_time')}",
            "",
            "**Demographics**",
            markdown_key_values(label_visit.get("demographics", {})),
            "",
            "**Diagnoses**",
            f"- `icd9_codes`: {label_visit.get('icd9_codes')}",
            f"- `icd9_names`: {label_visit.get('icd9_names')}",
            "",
            "**Labs**",
            labs_markdown(label_visit.get("lab_values", [])),
            "",
            "**Clinical Notes Preview**",
            label_visit.get("clinical_notes_preview") or "No note text.",
            "",
            "**Matched Visit-Level Sequence CSV Row**",
            markdown_key_values(label_visit.get("sequence_visit_row", {})),
            "",
        ]
    )

    prompt = packet.get("prompt", {})
    rationale = packet.get("rationale", {})
    lines.extend(
        [
            "## Prompt And Rationale Artifacts",
            "**Prompt Metadata**",
            markdown_key_values(prompt.get("breakdown", {})),
            "",
            "**Prompt User Preview**",
            slim_text(prompt.get("user", ""), args.max_prompt_chars) or "No prompt found.",
            "",
            "**Rationale Preview**",
            slim_text(rationale.get("rationale", ""), args.max_rationale_chars) or "No rationale found.",
            "",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def write_patient_packet(patient_dir: Path, packet: dict, args: argparse.Namespace) -> None:
    patient_dir.mkdir(parents=True, exist_ok=True)

    with (patient_dir / "packet.json").open("w", encoding="utf-8") as f:
        json.dump(packet, f, ensure_ascii=False, indent=2)

    (patient_dir / "dossier.md").write_text(
        render_dossier_markdown(packet, args),
        encoding="utf-8",
    )

    pd.DataFrame(packet["visit_summary_rows"]).to_csv(patient_dir / "visit_summary.csv", index=False)

    if packet.get("label_visit_tabular_row"):
        pd.DataFrame([packet["label_visit_tabular_row"]]).to_csv(
            patient_dir / "label_visit_tabular_row.csv",
            index=False,
        )

    seq_rows = []
    for visit in packet["input_visits"]:
        row = dict(visit.get("sequence_visit_row_full") or {})
        if row:
            row["packet_role"] = "input_visit"
            row["packet_patient_id"] = packet["patient_id"]
            seq_rows.append(row)
    label_row = dict(packet["label_visit"].get("sequence_visit_row_full") or {})
    if label_row:
        label_row["packet_role"] = "label_visit"
        label_row["packet_patient_id"] = packet["patient_id"]
        seq_rows.append(label_row)
    if seq_rows:
        pd.DataFrame(seq_rows).to_csv(patient_dir / "matched_sequence_visit_rows.csv", index=False)

    notes_dir = patient_dir / "notes"
    notes_dir.mkdir(exist_ok=True)
    for idx, visit in enumerate(packet["input_visits"], start=1):
        note_text = visit.get("clinical_notes_full", "")
        if note_text:
            (notes_dir / f"input_visit_{idx:02d}_{visit['visit_id']}.txt").write_text(
                note_text,
                encoding="utf-8",
            )
    label_note = packet["label_visit"].get("clinical_notes_full", "")
    if label_note:
        (notes_dir / f"label_visit_{packet['label_visit_id']}.txt").write_text(
            label_note,
            encoding="utf-8",
        )

    prompt_text = packet.get("prompt", {}).get("user", "")
    if prompt_text:
        (patient_dir / "prompt_user.txt").write_text(prompt_text, encoding="utf-8")
    rationale_text = packet.get("rationale", {}).get("rationale", "")
    if rationale_text:
        (patient_dir / "rationale.txt").write_text(rationale_text, encoding="utf-8")


def main() -> None:
    args = parse_args()

    patients_path = Path(args.patients_jsonl)
    records = load_jsonl_records(patients_path)
    filtered = filter_records(records, split=args.split, label=args.label)

    if not filtered:
        raise SystemExit("No patient records matched the requested filters.")

    if args.patient_id:
        wanted = {int(pid) for pid in args.patient_id}
        selected = [rec for rec in filtered if int(rec["patient_id"]) in wanted]
        missing = sorted(wanted - {int(rec["patient_id"]) for rec in selected})
        if missing:
            print(f"[warn] requested patient_id not found after filters: {missing}")
    else:
        selected = sample_records(
            records=filtered,
            sample_size=args.sample_size,
            sample_mode=args.sample_mode,
            seed=args.seed,
        )

    if not selected:
        raise SystemExit("No patient dossiers selected for export.")

    hadm_ids = collect_hadm_ids(selected)
    tabular_lookup = load_hadm_lookup(Path(args.tabular_csv), hadm_ids)
    visit_header = pd.read_csv(args.visit_csv, nrows=0).columns.tolist()
    visit_usecols = [col for col in visit_header if col != "note_text"]
    visit_lookup = load_hadm_lookup(Path(args.visit_csv), hadm_ids, usecols=visit_usecols)
    prompt_map = load_jsonl_map(Path(args.prompts_jsonl), key="patient_id")
    rationale_map = load_jsonl_map(Path(args.rationales_jsonl), key="patient_id")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_rows = []
    for rec in selected:
        packet = build_packet(
            record=rec,
            tabular_lookup=tabular_lookup,
            visit_lookup=visit_lookup,
            prompt_map=prompt_map,
            rationale_map=rationale_map,
            args=args,
        )
        patient_dir = output_dir / f"patient_{packet['patient_id']}"
        write_patient_packet(patient_dir, packet, args)
        index_rows.append(
            {
                "patient_id": packet["patient_id"],
                "subset_split": packet["subset_split"],
                "binary_stroke_label": packet["binary_stroke_label"],
                "binary_stroke_label_name": packet["binary_stroke_label_name"],
                "history_length": packet["history_length"],
                "label_visit_id": packet["label_visit_id"],
                "n_input_visits_with_notes": sum(
                    1 for visit in packet["input_visits"] if visit["note_char_count"] > 0
                ),
                "n_input_visits_with_retrieved_docs": sum(
                    1 for visit in packet["input_visits"] if len(visit["retrieved_docs"]) > 0
                ),
                "has_prompt": bool(packet.get("prompt")),
                "has_rationale": bool(packet.get("rationale")),
                "packet_dir": str(patient_dir),
            }
        )

    pd.DataFrame(index_rows).sort_values(
        ["subset_split", "binary_stroke_label", "patient_id"]
    ).to_csv(output_dir / "dossier_index.csv", index=False)

    split_counter = Counter(str(rec.get("subset_split")) for rec in selected)
    label_counter = Counter(build_patient_label(rec) for rec in selected)
    summary = {
        "source_patients_jsonl": str(patients_path),
        "n_selected": len(selected),
        "split_distribution": dict(split_counter),
        "label_distribution": dict(sorted(label_counter.items())),
        "filters": {
            "split": args.split,
            "label": args.label,
            "sample_size": args.sample_size,
            "sample_mode": args.sample_mode,
            "patient_ids": args.patient_id,
            "seed": args.seed,
        },
    }
    with (output_dir / "export_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Packets written to: {output_dir}")


if __name__ == "__main__":
    main()
