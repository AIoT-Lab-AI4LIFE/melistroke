#!/usr/bin/env python3
"""
Export a clinician-facing manifest of the data fields used across stroke experiments.

Outputs:
1. Markdown summary for discussion with specialists
2. JSON manifest for programmatic auditing
3. CSV files listing the actual columns / lab panels / sequence feature groups
4. A short discussion checklist to guide the meeting

Typical usage:
  /mnt/disk1/aiotlab/envs/mimiciv/bin/python tools/export_stroke_experiment_manifest.py \
    --output-dir results/clinician_review/feature_manifest
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export a manifest of stroke experiment inputs.")
    ap.add_argument("--tabular-config", default="configs/config.yaml")
    ap.add_argument("--note-config", default="configs/note_config.yaml")
    ap.add_argument("--fusion-config", default="configs/fusion_config.yaml")
    ap.add_argument("--sequence-config", default="configs/sequence_config.yaml")
    ap.add_argument("--sequence-note-config", default="configs/sequence_note_fusion_config.yaml")
    ap.add_argument("--sequence-carer-config", default="configs/sequence_carer_benchmark_config.yaml")
    ap.add_argument(
        "--sequence-note-carer-config",
        default="configs/sequence_note_fusion_carer_benchmark_config.yaml",
    )
    ap.add_argument(
        "--sequence-carer-model-config",
        default="configs/sequence_carer_model_benchmark_config.yaml",
    )
    ap.add_argument(
        "--carer-subset-config",
        default="data/carer_mimiciv_stroke_balanced/config_stroke_subset.yaml",
    )
    ap.add_argument(
        "--carer-patients-jsonl",
        default="data/carer_mimiciv_stroke_balanced/patients_with_docs.jsonl",
    )
    ap.add_argument(
        "--output-dir",
        default="results/clinician_review/feature_manifest",
    )
    return ap.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def header_columns(csv_path: str) -> list[str]:
    return pd.read_csv(csv_path, nrows=0).columns.tolist()


def classify_tabular_columns(columns: list[str], cfg: dict) -> dict[str, list[str]]:
    dataset = cfg["datasets"][cfg["current_dataset"]]
    target_col = dataset["target_col"]
    drop_cols = set(dataset.get("drop_cols", []))
    categorical = set(dataset.get("categorical_columns", []))

    id_cols = [col for col in columns if col in {"subject_id", "hadm_id"}]
    text_cols = [col for col in columns if col in {"clinical_text", "rad_text"}]
    demo_cols = [col for col in columns if col in {"age", "gender", "race", "calculated_bmi"}]
    label_cols = [target_col] if target_col in columns else []
    categorical_cols = [col for col in columns if col in categorical and col not in demo_cols]
    excluded_cols = sorted(drop_cols - set(text_cols))

    used_numeric = []
    for col in columns:
        if col in id_cols or col in label_cols or col in text_cols:
            continue
        if col in demo_cols or col in categorical_cols:
            continue
        if col in excluded_cols:
            continue
        used_numeric.append(col)

    return {
        "id_cols": id_cols,
        "label_cols": label_cols,
        "demographic_cols": demo_cols,
        "categorical_cols": categorical_cols,
        "used_numeric_cols": used_numeric,
        "text_cols": text_cols,
        "excluded_from_tabular_model": sorted(excluded_cols),
    }


def group_sequence_dynamic_features(features: list[str]) -> list[dict]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for feat in features:
        if feat.startswith("icd::") or feat.startswith("lab_z::") or feat.startswith("lab_mask::"):
            prefix, base = feat.split("::", 1)
            grouped[base].add(prefix)
            continue
        if feat == "delta_days":
            grouped["delta_days"].add("raw")
            continue
        parts = feat.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in {"max", "mean", "min"}:
            grouped[parts[0]].add(parts[1])
        else:
            grouped[feat].add("raw")

    rows = []
    for base in sorted(grouped):
        rows.append(
            {
                "feature_group": base,
                "aggregations": ",".join(sorted(grouped[base])),
                "n_variants": len(grouped[base]),
            }
        )
    return rows


def summarize_carer_jsonl(path: str) -> dict:
    total_patients = 0
    total_input_visits = 0
    visits_with_notes = 0
    visits_with_docs = 0
    history_lengths = []
    label_counter = Counter()

    with open(path, "r", errors="ignore") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            total_patients += 1
            label = int(rec.get("labels", {}).get("stroke", 0))
            label_counter[label] += 1
            visits = rec.get("input_visits", [])
            history_lengths.append(len(visits))
            total_input_visits += len(visits)
            for visit in visits:
                if str(visit.get("clinical_notes", "") or "").strip():
                    visits_with_notes += 1
                if visit.get("retrieved_docs"):
                    visits_with_docs += 1

    avg_history = (sum(history_lengths) / len(history_lengths)) if history_lengths else 0.0
    max_history = max(history_lengths) if history_lengths else 0
    note_coverage = (visits_with_notes / total_input_visits) if total_input_visits else 0.0
    docs_coverage = (visits_with_docs / total_input_visits) if total_input_visits else 0.0

    return {
        "n_patients": total_patients,
        "label_distribution": dict(sorted(label_counter.items())),
        "total_input_visits": total_input_visits,
        "avg_history_length": round(avg_history, 3),
        "max_history_length": max_history,
        "visits_with_notes": visits_with_notes,
        "note_coverage": round(note_coverage, 4),
        "visits_with_retrieved_docs": visits_with_docs,
        "retrieved_doc_coverage": round(docs_coverage, 4),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def build_manifest(args: argparse.Namespace) -> dict:
    tab_cfg = load_yaml(args.tabular_config)
    note_cfg = load_yaml(args.note_config)
    fusion_cfg = load_yaml(args.fusion_config)
    seq_cfg = load_yaml(args.sequence_config)
    seq_note_cfg = load_yaml(args.sequence_note_config)
    seq_carer_cfg = load_yaml(args.sequence_carer_config)
    seq_note_carer_cfg = load_yaml(args.sequence_note_carer_config)
    seq_carer_model_cfg = load_yaml(args.sequence_carer_model_config)
    carer_subset_cfg = load_yaml(args.carer_subset_config)

    tab_dataset_cfg = tab_cfg["datasets"][tab_cfg["current_dataset"]]
    tabular_columns = header_columns(tab_dataset_cfg["path"])
    tabular_schema = classify_tabular_columns(tabular_columns, tab_cfg)

    note_data_cfg = note_cfg["data"]
    note_experiments = note_cfg.get("experiments", {})

    fusion_experiments = fusion_cfg.get("experiments", {})
    fusion_text_backbones = sorted(
        {
            str(exp["backbones"]["text"]["type"])
            for exp in fusion_experiments.values()
            if "backbones" in exp and "text" in exp["backbones"]
        }
    )
    fusion_strategies = sorted(
        {
            str(exp["fusion"].get("strategy"))
            for exp in fusion_experiments.values()
            if "fusion" in exp and exp["fusion"].get("strategy") is not None
        }
    )

    seq_feature_meta = load_json(seq_cfg["paths"]["feature_meta_json"])
    seq_dynamic = list(seq_feature_meta.get("dyn_feature_names", seq_feature_meta.get("dynamic_features", [])))
    seq_static = list(seq_feature_meta.get("static_feature_names", seq_feature_meta.get("static_features", [])))

    seq_note_feature_meta = load_json(seq_note_cfg["paths"]["feature_meta_json"])
    seq_note_dynamic = list(
        seq_note_feature_meta.get("dyn_feature_names", seq_note_feature_meta.get("dynamic_features", []))
    )

    carer_lab_items = carer_subset_cfg["preprocess"]["lab_items"]
    carer_labs = [
        {
            "name": item["name"],
            "itemid": item["itemid"],
            "unit": item["unit"],
            "normal_low": item["low"],
            "normal_high": item["high"],
            "plausible_low": carer_subset_cfg["preprocess"]["plausible_bounds"][item["name"]][0],
            "plausible_high": carer_subset_cfg["preprocess"]["plausible_bounds"][item["name"]][1],
        }
        for item in carer_lab_items
    ]

    carer_jsonl_summary = summarize_carer_jsonl(args.carer_patients_jsonl)

    note_encoder_cfg = seq_note_carer_cfg["note_encoder"]
    note_fusion_experiments = seq_note_carer_cfg["experiments"]
    note_fusion_base_models = sorted(
        {
            str(exp["model"].get("base_type", exp["model"].get("type")))
            for exp in note_fusion_experiments.values()
        }
    )

    note_fusion_strategies = sorted(
        {
            str(
                exp["model"].get("fusion", {}).get(
                    "strategy",
                    exp["model"].get("late_fusion", {}).get("strategy"),
                )
            )
            for exp in note_fusion_experiments.values()
        }
    )

    carer_model_experiments = seq_carer_model_cfg["experiments"]

    manifest = {
        "tabular_benchmark": {
            "dataset_path": tab_dataset_cfg["path"],
            "target_col": tab_dataset_cfg["target_col"],
            "schema": tabular_schema,
            "models": tab_cfg.get("models_to_run", []),
            "cv": tab_cfg.get("cv_strategy", {}),
        },
        "text_note_benchmark": {
            "note_path": note_data_cfg["note_path"],
            "tabular_label_path": note_data_cfg["tabular_path"],
            "clinical_col": note_data_cfg["clinical_col"],
            "radiology_col": note_data_cfg["radiology_col"],
            "label_col": note_data_cfg["label_col"],
            "combined_text_rule": "combined_text = clinical_text + radiology_text after preprocessing",
            "remove_empty_notes": bool(note_data_cfg.get("remove_empty_notes", True)),
            "min_text_length_words": int(note_data_cfg.get("min_text_length", 5)),
            "configured_text_backbones": sorted(note_experiments.keys()),
        },
        "tabular_text_fusion_benchmark": {
            "data_path": fusion_cfg["paths"]["data_path"],
            "text_columns": [
                fusion_cfg["paths"]["text_col_clinical"],
                fusion_cfg["paths"]["text_col_radiology"],
            ],
            "tabular_categorical_cols": fusion_cfg["paths"]["cat_cols"],
            "text_backbones_seen_in_config": fusion_text_backbones,
            "fusion_strategies_seen_in_config": fusion_strategies,
        },
        "legacy_sequence_benchmark": {
            "sequence_npz": seq_cfg["paths"]["sequence_npz"],
            "meta_csv": seq_cfg["paths"]["meta_csv"],
            "feature_meta_json": seq_cfg["paths"]["feature_meta_json"],
            "variant_output_dir": seq_cfg["paths"]["root_output_dir"],
            "task": seq_cfg.get("task", {}),
            "dynamic_feature_count": len(seq_dynamic),
            "static_feature_count": len(seq_static),
            "dynamic_feature_groups": group_sequence_dynamic_features(seq_dynamic),
            "static_features": seq_static,
            "current_default_experiments": list(seq_cfg.get("experiments", {}).keys()),
        },
        "legacy_sequence_note_fusion": {
            "sequence_npz": seq_note_cfg["paths"]["sequence_npz"],
            "visit_csv": seq_note_cfg["paths"]["visit_csv"],
            "note_text_col": seq_note_cfg["note_encoder"]["text_col"],
            "note_source": "visit_csv.note_text aligned back to historical hadm_id",
            "text_encoder": {
                "type": seq_note_cfg["note_encoder"]["type"],
                "hf_checkpoint": seq_note_cfg["note_encoder"]["hf_checkpoint"],
                "max_length": int(seq_note_cfg["note_encoder"]["max_length"]),
                "chunk_overlap": int(seq_note_cfg["note_encoder"]["chunk_overlap"]),
                "chunk_pooling": seq_note_cfg["note_encoder"]["chunk_pooling"],
                "normalize_embeddings": bool(seq_note_cfg["note_encoder"]["normalize_embeddings"]),
            },
            "dynamic_feature_count": len(seq_note_dynamic),
            "supported_fusion_strategies_in_config": sorted(
                {
                    str(exp["model"]["fusion"]["strategy"])
                    for exp in seq_note_cfg.get("experiments", {}).values()
                    if "fusion" in exp.get("model", {})
                }
            ),
        },
        "unified_carer_style_benchmark": {
            "patients_jsonl": seq_carer_cfg["data"]["patients_jsonl"],
            "current_summary": carer_jsonl_summary,
            "task": seq_carer_cfg.get("task", {}),
            "visit_definition": "input_visits -> predict label_visit.stroke",
            "structured_fields": {
                "delta_days": bool(seq_carer_cfg["data"].get("include_delta_days", True)),
                "max_icd_codes": int(seq_carer_cfg["data"]["max_icd_codes"]),
                "include_icd_other_bucket": bool(seq_carer_cfg["data"]["include_icd_other_bucket"]),
                "lab_names": list(seq_carer_cfg["data"]["lab_names"]),
                "include_lab_mask_features": bool(seq_carer_cfg["data"].get("include_lab_mask_features", True)),
                "include_static_demo": bool(seq_carer_cfg["data"].get("include_static_demo", True)),
            },
            "cv": seq_carer_cfg["cv"],
            "experiments": list(seq_carer_cfg["experiments"].keys()),
        },
        "unified_sequence_note_fusion": {
            "patients_jsonl": seq_note_carer_cfg["data"]["patients_jsonl"],
            "note_source": "input_visits[].clinical_notes (visit-level)",
            "note_construction": {
                "upstream_note_sources": ["discharge notes", "radiology notes"],
                "per_admission_max_chars_before_modeling": int(carer_subset_cfg["preprocess"]["max_note_length"]),
                "historical_level": "one note string per historical visit",
            },
            "text_encoder": {
                "type": note_encoder_cfg["type"],
                "hf_checkpoint": note_encoder_cfg["hf_checkpoint"],
                "max_length": int(note_encoder_cfg["max_length"]),
                "chunk_overlap": int(note_encoder_cfg["chunk_overlap"]),
                "chunk_pooling": note_encoder_cfg["chunk_pooling"],
                "freeze": bool(note_encoder_cfg["freeze"]),
                "normalize_embeddings": bool(note_encoder_cfg["normalize_embeddings"]),
            },
            "fusion_base_models": note_fusion_base_models,
            "fusion_strategies_in_config": note_fusion_strategies,
            "experiments": list(note_fusion_experiments.keys()),
        },
        "carer_rationale_model": {
            "patients_jsonl": seq_carer_model_cfg["data"]["patients_jsonl"],
            "rationales_jsonl": seq_carer_model_cfg["data"]["rationales_jsonl"],
            "raw_notes_directly_used": False,
            "retrieved_docs_directly_used": False,
            "reason_text_used": True,
            "prompt_budget": {
                "notes_tokens_per_visit": int(carer_subset_cfg["rationale"]["notes_tokens_per_visit"]),
                "docs_tokens_total": int(carer_subset_cfg["rationale"]["docs_tokens_total"]),
                "max_reason_tokens_train": int(carer_subset_cfg["training"]["max_reason_tokens"]),
            },
            "experiments": {
                name: {
                    "rationale_enabled": bool(exp.get("rationale", {}).get("enabled", True)),
                    "clinical_longformer": exp["model"]["clinical_longformer"],
                    "freeze_reason_layers": int(exp["model"]["freeze_reason_layers"]),
                }
                for name, exp in carer_model_experiments.items()
            },
        },
        "carer_lab_panel": carer_labs,
    }
    return manifest


def render_manifest_markdown(manifest: dict) -> str:
    tab = manifest["tabular_benchmark"]
    text_note = manifest["text_note_benchmark"]
    fusion = manifest["tabular_text_fusion_benchmark"]
    legacy_seq = manifest["legacy_sequence_benchmark"]
    legacy_note_seq = manifest["legacy_sequence_note_fusion"]
    unified = manifest["unified_carer_style_benchmark"]
    unified_note = manifest["unified_sequence_note_fusion"]
    carer_model = manifest["carer_rationale_model"]

    lines = [
        "# Stroke Experiment Input Manifest",
        "",
        "## 1. Flat Tabular Benchmark",
        f"- `dataset_path`: {tab['dataset_path']}",
        f"- `target_col`: {tab['target_col']}",
        f"- `id_cols`: {tab['schema']['id_cols']}",
        f"- `demographic_cols`: {tab['schema']['demographic_cols']}",
        f"- `categorical_cols`: {tab['schema']['categorical_cols']}",
        f"- `used_numeric_cols`: {len(tab['schema']['used_numeric_cols'])} fields",
        f"- `text_cols kept out of tabular model`: {tab['schema']['text_cols']}",
        f"- `flat models`: {tab['models']}",
        "",
        "## 2. Admission-Level Text Note Benchmark",
        f"- `note_path`: {text_note['note_path']}",
        f"- `clinical_col`: {text_note['clinical_col']}",
        f"- `radiology_col`: {text_note['radiology_col']}",
        f"- `combined_text_rule`: {text_note['combined_text_rule']}",
        f"- `remove_empty_notes`: {text_note['remove_empty_notes']}",
        f"- `min_text_length_words`: {text_note['min_text_length_words']}",
        f"- `configured_text_backbones`: {text_note['configured_text_backbones']}",
        "",
        "## 3. Admission-Level Tabular + Text Fusion",
        f"- `data_path`: {fusion['data_path']}",
        f"- `text_columns`: {fusion['text_columns']}",
        f"- `text_backbones_seen_in_config`: {fusion['text_backbones_seen_in_config']}",
        f"- `fusion_strategies_seen_in_config`: {fusion['fusion_strategies_seen_in_config']}",
        "",
        "## 4. Legacy Longitudinal Sequence Benchmark",
        f"- `sequence_npz`: {legacy_seq['sequence_npz']}",
        f"- `meta_csv`: {legacy_seq['meta_csv']}",
        f"- `dynamic_feature_count`: {legacy_seq['dynamic_feature_count']}",
        f"- `static_feature_count`: {legacy_seq['static_feature_count']}",
        f"- `current_default_experiments`: {legacy_seq['current_default_experiments']}",
        "",
        "## 5. Legacy Sequence + Note Fusion",
        f"- `visit_csv`: {legacy_note_seq['visit_csv']}",
        f"- `note_source`: {legacy_note_seq['note_source']}",
        f"- `text_encoder`: {legacy_note_seq['text_encoder']}",
        f"- `supported_fusion_strategies_in_config`: {legacy_note_seq['supported_fusion_strategies_in_config']}",
        "",
        "## 6. Unified CARER-Style Benchmark",
        f"- `patients_jsonl`: {unified['patients_jsonl']}",
        f"- `visit_definition`: {unified['visit_definition']}",
        f"- `n_patients`: {unified['current_summary']['n_patients']}",
        f"- `label_distribution`: {unified['current_summary']['label_distribution']}",
        f"- `avg_history_length`: {unified['current_summary']['avg_history_length']}",
        f"- `note_coverage`: {unified['current_summary']['note_coverage']}",
        f"- `retrieved_doc_coverage`: {unified['current_summary']['retrieved_doc_coverage']}",
        f"- `structured_fields`: {unified['structured_fields']}",
        f"- `experiments`: {unified['experiments']}",
        "",
        "## 7. Unified Sequence + Direct Note Fusion",
        f"- `patients_jsonl`: {unified_note['patients_jsonl']}",
        f"- `note_source`: {unified_note['note_source']}",
        f"- `note_construction`: {unified_note['note_construction']}",
        f"- `text_encoder`: {unified_note['text_encoder']}",
        f"- `fusion_base_models`: {unified_note['fusion_base_models']}",
        f"- `fusion_strategies_in_config`: {unified_note['fusion_strategies_in_config']}",
        f"- `experiments`: {unified_note['experiments']}",
        "",
        "## 8. CARER Rationale Model",
        f"- `patients_jsonl`: {carer_model['patients_jsonl']}",
        f"- `rationales_jsonl`: {carer_model['rationales_jsonl']}",
        f"- `raw_notes_directly_used`: {carer_model['raw_notes_directly_used']}",
        f"- `retrieved_docs_directly_used`: {carer_model['retrieved_docs_directly_used']}",
        f"- `reason_text_used`: {carer_model['reason_text_used']}",
        f"- `prompt_budget`: {carer_model['prompt_budget']}",
        f"- `experiments`: {list(carer_model['experiments'].keys())}",
        "",
        "## 9. CARER Lab Panel",
    ]

    for lab in manifest["carer_lab_panel"]:
        lines.append(
            f"- `{lab['name']}` | ITEMID={lab['itemid']} | unit={lab['unit']} | "
            f"normal=[{lab['normal_low']}, {lab['normal_high']}] | "
            f"plausible=[{lab['plausible_low']}, {lab['plausible_high']}]"
        )

    return "\n".join(lines).strip() + "\n"


def build_discussion_checklist(manifest: dict) -> str:
    labs = ", ".join(lab["name"] for lab in manifest["carer_lab_panel"])
    return (
        "# Clinician Discussion Checklist\n\n"
        "## Signals already used\n"
        f"- Flat tabular benchmark uses demographics, risk factors, vitals/labs, and two text fields (`clinical_text`, `rad_text`).\n"
        f"- Unified CARER-style benchmark uses demographics, ICD history, time gaps, and this 18-lab panel: {labs}.\n"
        "- Direct note-fusion benchmark uses historical `clinical_notes` per visit.\n"
        "- CARER rationale benchmark uses generated rationale text, not raw notes directly.\n\n"
        "## Questions to ask stroke specialists\n"
        "- Are these labs clinically appropriate for stroke forecasting, or are important labs missing?\n"
        "- Should medications be added explicitly, for example antiplatelets, anticoagulants, antihypertensives, statins, insulin?\n"
        "- Should imaging findings be represented more explicitly instead of relying only on free text?\n"
        "- Are procedure/history signals missing, for example thrombectomy, craniotomy, prior carotid intervention, dialysis?\n"
        "- Should we distinguish first-ever stroke vs recurrent stroke instead of a single binary label?\n"
        "- For historical notes, which note categories are actually most informative: discharge, radiology, consults, nursing, ED, progress notes?\n"
        "- Is full-admission evidence acceptable, or should the model only see information available in the first 24h / 48h of each visit?\n"
        "- Are there key structured variables that should be retained even if they are sparse or noisy?\n"
        "- Are there variables that should not be used because they leak the diagnosis or are not clinically realistic at prediction time?\n"
    )


def main() -> None:
    args = parse_args()
    manifest = build_manifest(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "stroke_experiment_input_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    (output_dir / "stroke_experiment_input_manifest.md").write_text(
        render_manifest_markdown(manifest),
        encoding="utf-8",
    )
    (output_dir / "clinician_discussion_checklist.md").write_text(
        build_discussion_checklist(manifest),
        encoding="utf-8",
    )

    tab_rows = []
    for group_name, cols in manifest["tabular_benchmark"]["schema"].items():
        for col in cols:
            tab_rows.append({"column": col, "group": group_name})
    write_csv(output_dir / "tabular_benchmark_columns.csv", tab_rows)

    write_csv(
        output_dir / "legacy_sequence_dynamic_groups.csv",
        manifest["legacy_sequence_benchmark"]["dynamic_feature_groups"],
    )
    write_csv(
        output_dir / "legacy_sequence_static_features.csv",
        [{"feature": feat} for feat in manifest["legacy_sequence_benchmark"]["static_features"]],
    )
    write_csv(output_dir / "carer_lab_panel.csv", manifest["carer_lab_panel"])
    write_csv(
        output_dir / "carer_model_experiments.csv",
        [
            {"experiment": name, **cfg}
            for name, cfg in manifest["carer_rationale_model"]["experiments"].items()
        ],
    )

    print(f"Manifest written to: {output_dir}")


if __name__ == "__main__":
    main()
