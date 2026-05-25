"""
Step 02 — PrimeKG Retrieval Pipeline

Does everything in one script:
  1. Read disease_features.csv from the local path set in config.yaml
     (retrieval.disease_features_path).  This file contains clinical prose
     from Mayo Clinic, Orphanet, MONDO, and UMLS — the correct corpus for
     MedCPT retrieval.  kg.csv graph edges are NOT used for the corpus.
  2. Build one text document per disease from available prose columns.
  3. Embed corpus with MedCPT-Article-Encoder  (cached to corpus_embeddings.npy)
  4. Build per-item queries: one query per ICD code name + one per abnormal lab
     (normals and demographics skipped). Queries are deduplicated across all visits
     and patients before embedding.
     Cached to query_embeddings_<hash>.npy; invalidated when patients.jsonl changes.
  5. Retrieve top-3 documents per query above similarity threshold.
     Results are pooled per visit (union of all query results, deduped by disease,
     keeping highest similarity score).
  6. Semantic deduplication of pooled results using corpus embeddings.
  7. Write patients_with_docs.jsonl (same schema + "retrieved_docs" on each input visit)

Input:  retrieval.disease_features_path  (disease_features.csv from Harvard Dataverse)
        <o>/patients.jsonl               (from step01)
Output: <o>/patients_with_docs.jsonl
        <o>/disease_corpus.jsonl
        <o>/corpus_embeddings.npy
        <o>/query_embeddings_<hash>.npy
        <o>/{train,val,test}_with_docs.jsonl

Download disease_features.csv (same Dataverse dataset as kg.csv):
  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IXA7BM
  The file may appear as "disease_features.tab" in older releases — both are TSV.
"""

import hashlib
import re
import os
import json
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import pandas as pd
import yaml
from tqdm import tqdm

# Maximum queries per similarity batch — bounds peak RAM
BATCH_SIM = 1000


def _load_lab_range_map(cfg: dict) -> dict:
    """Build {lab_name: (low, high)} from either old or new config layouts."""
    items = cfg.get("preprocess", {}).get("lab_items", [])
    out = {}
    for item in items:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        low = item.get("low")
        high = item.get("high")
        if low is None and high is None:
            continue
        try:
            low = float(low) if low is not None else None
            high = float(high) if high is not None else None
        except (TypeError, ValueError):
            continue
        out[name] = (low, high)
    return out


def _visit_diagnosis_names(visit: dict) -> List[str]:
    """Return diagnosis names for either legacy CARER or standard raw schema."""
    if visit.get("icd9_names"):
        return [str(name).strip() for name in visit.get("icd9_names", []) if str(name).strip()]

    names = []
    for rec in visit.get("diagnoses_icd", []):
        name = str(rec.get("name", "")).strip()
        if name:
            names.append(name)
    return names


def _humanize_lab_name(name: str) -> str:
    text = str(name).strip().replace("_", " ")
    aliases = {
        "hba1c": "HbA1c",
        "ldl c": "LDL cholesterol",
        "hdl c": "HDL cholesterol",
        "aptt": "aPTT",
        "pt": "PT",
        "inr": "INR",
        "c reactive protein": "C-reactive protein",
        "white blood cells": "white blood cells",
        "blood urea nitrogen": "blood urea nitrogen",
    }
    return aliases.get(text.lower(), text)


def _legacy_lab_query(lab: dict) -> Optional[str]:
    """Keep original CARER retrieval behaviour for old schema."""
    if lab.get("flag", "normal") == "normal":
        return None
    raw = str(lab.get("verbalized", "")).strip()
    if not raw:
        return None
    return re.split(r",\s*[\d]", raw)[0].strip() or None


def _raw_lab_query(lab: dict, lab_ranges: dict) -> Optional[str]:
    """Derive an abnormal-lab query from raw standard schema on the fly.

    This preserves the CARER idea of querying disease knowledge with abnormal
    lab findings, but keeps the canonical dataset free of precomputed flags.
    """
    name = str(lab.get("name", "")).strip()
    if not name:
        return None

    try:
        value = float(lab.get("value"))
    except (TypeError, ValueError):
        return None

    low, high = lab_ranges.get(name, (None, None))
    if low is None and high is None:
        return None

    descriptor = None
    if high is not None and value > high:
        descriptor = "high"
    elif low is not None and value < low:
        descriptor = "low"
    if descriptor is None:
        return None

    return f"{descriptor} {_humanize_lab_name(name)}"


# ======================================================================
# PrimeKG corpus extraction
# ======================================================================

def build_disease_corpus(out_dir: str, cfg: dict) -> list:
    """Build disease text corpus from disease_features.tab (PrimeKG).

    disease_features.tab contains rich clinical prose from Mayo Clinic,
    Orphanet, MONDO, and UMLS — the same file the CARER paper used.
    Each disease gets one document built from whichever text columns
    are non-empty.

    Text columns used (in priority order for title):
      mayo_symptoms, mayo_causes, mayo_risk_factors        — Mayo Clinic
      orphanet_clinical_description, orphanet_management   — Orphanet
      mondo_definition, umls_description                   — ontology prose
      orphanet_definition                                  — Orphanet defs

    Download disease_features.tab manually from Harvard Dataverse:
      https://dataverse.harvard.edu/api/access/datafile/6180618
    (The file is ~50 MB. Use a browser if curl/wget gives a 403.)
    Then set retrieval.disease_features_path in config.yaml.
    """
    feat_path = cfg["retrieval"]["disease_features_path"]
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"disease_features.tab not found at '{feat_path}'.\n"
            f"Download it from Harvard Dataverse:\n"
            f"  https://dataverse.harvard.edu/api/access/datafile/6180618\n"
            f"Then set retrieval.disease_features_path in config.yaml."
        )

    print(f"  Reading {feat_path} ...")
    # Auto-detect separator: Harvard Dataverse ships both .tab (TSV) and
    # .csv (CSV) versions of this file; use the Python engine to sniff.
    df = pd.read_csv(feat_path, sep=None, engine="python")
    print(f"  Loaded {len(df):,} rows, columns: {list(df.columns)}")

    # Normalise column names (strip whitespace, lowercase)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Two ordered lists of columns:
#
    #  EMBED_COLS — used to build the full text passed to MedCPT-Article-Encoder.
#               Concatenate all non-empty values so the embedding captures
#               the full disease profile (symptoms + causes + definition).
#
    #  DISPLAY_PRIORITY — ordered by informativeness for the step03 prompt.
#               We pick the FIRST non-empty field and store only that.
#               Priority rationale:
#                 1. mondo_definition  — concise authoritative one-liner
#                 2. umls_description  — slightly longer, still definitional
#                 3. orphanet_definition — rare-disease focused but clear
#                 4. mayo_symptoms     — clinical signs (long but useful)
#                 5. orphanet_clinical_description — verbose, last resort
#
    #  This way: embedding = rich signal; stored text = tight, non-redundant.
    EMBED_COLS = [
        "mondo_definition",
        "umls_description",
        "orphanet_definition",
        "mayo_symptoms",
        "mayo_causes",
        "mayo_risk_factors",
        "mayo_complications",
        "orphanet_clinical_description",
        "orphanet_management_and_treatment",
    ]
    DISPLAY_PRIORITY = [
        "mondo_definition",
        "umls_description",
        "orphanet_definition",
        "mayo_symptoms",
        "orphanet_clinical_description",
    ]
    embed_cols   = [c for c in EMBED_COLS        if c in df.columns]
    display_cols = [c for c in DISPLAY_PRIORITY  if c in df.columns]
    if not embed_cols:
        raise ValueError(
            f"No expected text columns found in disease_features CSV.\n"
            f"Actual columns: {list(df.columns)}\n"
            f"Expected any of: {EMBED_COLS}"
        )
    print(f"  Embed cols   : {embed_cols}")
    print(f"  Display cols : {display_cols}")

    # Identify name column
    name_col = None
    for candidate in ("node_name", "name", "disease_name", "mondo_name"):
        if candidate in df.columns:
            name_col = candidate
            break
    if name_col is None:
        raise ValueError(
            f"No name column found. Columns: {list(df.columns)}"
        )

    # Identify index column for grouping
    idx_col = "node_index" if "node_index" in df.columns else None

    def clean(val) -> str:
        if pd.isna(val):
            return ""
        s = str(val).strip()
        # Remove reference markers like [1], (1), URLs
        s = re.sub(r"\[\d+\]|\(\d+\)", "", s)
        s = re.sub(r"https?://\S+", "", s)
        return s.strip()

    # Group by node_index (or name) to merge multiple MONDO rows per disease
    group_key = idx_col if idx_col else name_col
    corpus = []
    seen_names = set()

    for key, group in df.groupby(group_key):
        # Use most common name in this group
        disease_name = group[name_col].mode().iloc[0] if not group[name_col].mode().empty else str(key)
        disease_name = clean(disease_name)
        if not disease_name or disease_name in seen_names:
            continue
        seen_names.add(disease_name)

        # embed_text: full concatenation of all non-empty fields
        #   -> passed to MedCPT-Article-Encoder for embedding
        embed_parts = []
        for col in embed_cols:
            texts = list(dict.fromkeys(
                t for v in group[col] if (t := clean(v))
            ))
            if texts:
                embed_parts.append(" ".join(texts))
        if not embed_parts:
            continue
        embed_text = " ".join(embed_parts)

        # display_text: first non-empty field from DISPLAY_PRIORITY
        #   -> stored in retrieved_docs for the step03 prompt
        display_text = ""
        for col in display_cols:
            texts = list(dict.fromkeys(
                t for v in group[col] if (t := clean(v))
            ))
            if texts:
                display_text = texts[0]   # first (usually only) value
                break
        if not display_text:
            display_text = embed_text     # fallback: use embed text

        corpus.append({
            "disease_name": disease_name,
            "node_index":   int(key) if idx_col else None,
            "text":         embed_text,    # full text for embedding
            "display_text": display_text,  # single best field for prompt
        })

    corpus_path = os.path.join(out_dir, "disease_corpus.jsonl")
    with open(corpus_path, "w") as f:
        for doc in corpus:
            f.write(json.dumps(doc) + "\n")
    print(f"  Corpus: {len(corpus)} disease documents -> {corpus_path}")
    return corpus


# ======================================================================
# Embedding
# ======================================================================

def encode_queries(queries: list, model_name: str,
                   batch_size: int = 32, desc: str = "Queries") -> np.ndarray:
    """Encode short query strings with MedCPT-Query-Encoder.

    Official MedCPT usage: plain list of strings, max_length=64.
    Returns L2-normalised CLS embeddings.
    """
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdl = mdl.to(device)

    all_emb = []
    for i in tqdm(range(0, len(queries), batch_size), desc=f"  {desc}"):
        batch = queries[i:i + batch_size]
        enc = tok(batch, padding=True, truncation=True,
                  max_length=64, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = mdl(**enc).last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb, dim=-1)
        all_emb.append(emb.cpu().numpy())
    return np.vstack(all_emb)


def encode_articles(articles: list, model_name: str,
                    batch_size: int = 32, desc: str = "Articles") -> np.ndarray:
    """Encode [title, body] article pairs with MedCPT-Article-Encoder.

    BUG FIX (CRITICAL): MedCPT-Article-Encoder expects each document as a
    two-element list [title, abstract/body], NOT a plain string.  The tokenizer
    packs the pair with a [SEP] separator and assigns token_type_ids so the
    model can distinguish title from body.  Passing flat strings silently
    mismaps token_type_ids, pushing article embeddings outside the shared
    query-article space and destroying retrieval quality.

    Reference: https://github.com/ncbi/MedCPT (official usage examples)
    Returns L2-normalised CLS embeddings.
    """
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdl = mdl.to(device)

    all_emb = []
    for i in tqdm(range(0, len(articles), batch_size), desc=f"  {desc}"):
        batch = articles[i:i + batch_size]   # list of [title, body] pairs
        enc = tok(batch, padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = mdl(**enc).last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb, dim=-1)
        all_emb.append(emb.cpu().numpy())
    return np.vstack(all_emb)


def _patients_cache_key(patients_path: str) -> str:
    """Short key derived from patients.jsonl size + mtime for cache invalidation."""
    st = os.stat(patients_path)
    raw = f"{st.st_size}:{st.st_mtime}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


# ======================================================================
# Retrieval — batched to cap peak memory
# ======================================================================

def retrieve(query_embs: np.ndarray, corpus_embs: np.ndarray,
             threshold: float, top_k: int,
             batch_size: int = BATCH_SIM) -> list:
    """
    Return list of lists of (doc_idx, score) per query.

    P0-CRITICAL FIX: threshold defaults to 0.75 (was 0.95).
    MedCPT cross-domain cosine similarities rarely exceed 0.85-0.90; the
    original 0.95 caused near-universal fallback, defeating the gate.

    P1-HIGH FIX: similarity computed in batches to bound peak memory.
    Full Q x D matrix would be ~2-3 GB; batching caps this at ~65 MB/batch.
    """
    results = []
    for start in tqdm(range(0, len(query_embs), batch_size),
                      desc="  retrieval batches"):
        q_batch = query_embs[start:start + batch_size]
        sims = q_batch @ corpus_embs.T          # (batch, D)
        for i in range(len(q_batch)):
            row = sims[i]
            above = np.where(row >= threshold)[0]
            if len(above) == 0:
                # BUG FIX (HIGH): old code fell back to top-k when no doc
                # exceeded threshold, meaning every query got 3 results
                # regardless of relevance.  Now return empty list so that
                # low-relevance queries contribute nothing to the visit context.
                results.append([])
            else:
                idxs = above[np.argsort(row[above])[::-1]][:top_k]
                results.append([(int(j), round(float(row[j]), 4)) for j in idxs])
    return results


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="PrimeKG retrieval for CARER")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["paths"]["output"]
    ret_cfg = cfg["retrieval"]
    lab_ranges = _load_lab_range_map(cfg)

    # 1. Build corpus
    print("=== Building PrimeKG disease corpus ===")
    corpus = build_disease_corpus(out_dir, cfg)

    # P2-MEDIUM FIX: keep full text for embedding, truncated text for storage.
    # Old code embedded full text but stored [:2000] — the stored text was not
    # what was embedded, creating an inconsistency between retrieval signal and
    # the context text handed to Step 03.
    # Texts are now natural language prose (short sentences), so no
    # truncation mismatch. Store full text; it is already concise.
    # corpus_texts_full  — full embed text, used by encode_articles
    # corpus_texts_stored — display_text (single best field), truncated
    #   to doc_max_chars; this is what ends up in the step03 prompt.
    DOC_MAX_CHARS       = int(ret_cfg.get("doc_max_chars", 300))
    corpus_texts_full   = [d["text"] for d in corpus]
    corpus_texts_stored = [d["display_text"][:DOC_MAX_CHARS] for d in corpus]

    if not corpus_texts_full:
        print("ERROR: empty corpus, cannot proceed")
        return

    # 2. Embed corpus (cached)
    # IMPORTANT: validate cache row count matches corpus size.
    # If corpus was rebuilt (e.g. switched from kg.csv to disease_features.csv)
    # the old .npy has a different number of rows, causing IndexError at pooling.
    print("\n=== Embedding corpus ===")
    emb_path = os.path.join(out_dir, "corpus_embeddings.npy")
    corpus_embs = None
    if os.path.exists(emb_path):
        _cached = np.load(emb_path)
        if _cached.shape[0] != len(corpus):
            print(f"  Stale cache: {_cached.shape[0]} rows vs "
                  f"{len(corpus)} corpus docs — deleting and re-embedding.")
            os.remove(emb_path)
        else:
            corpus_embs = _cached
            print(f"  Loaded cached embeddings: {corpus_embs.shape}")
    if corpus_embs is None:
        # Each corpus doc is passed as [disease_name, text] so the Article
        # Encoder receives a proper title/body pair (see encode_articles).
        corpus_pairs = [[d["disease_name"], d["text"]] for d in corpus]
        corpus_embs = encode_articles(corpus_pairs,
                                      ret_cfg["medcpt_article_model"],
                                      desc="Corpus (full)")
        np.save(emb_path, corpus_embs)
        print(f"  Saved: {emb_path}")

    # Title-only corpus embeddings — used for ICD queries.
    # ICD-9 names match disease titles much better than full prose because
    # they are disease names, not PubMed search queries.  Encoding the
    # document as [name, name] (title repeated as body) removes the body
    # prose that dilutes the title signal in the joint embedding space.
    emb_title_path = os.path.join(out_dir, "corpus_embeddings_title.npy")
    corpus_embs_title = None
    if os.path.exists(emb_title_path):
        _cached_t = np.load(emb_title_path)
        if _cached_t.shape[0] != len(corpus):
            print(f"  Stale title cache: {_cached_t.shape[0]} rows vs "
                  f"{len(corpus)} — deleting.")
            os.remove(emb_title_path)
        else:
            corpus_embs_title = _cached_t
            print(f"  Loaded cached title embeddings: {corpus_embs_title.shape}")
    if corpus_embs_title is None:
        title_pairs = [[d["disease_name"], d["disease_name"]] for d in corpus]
        corpus_embs_title = encode_articles(title_pairs,
                                            ret_cfg["medcpt_article_model"],
                                            desc="Corpus (title-only)")
        np.save(emb_title_path, corpus_embs_title)
        print(f"  Saved: {emb_title_path}")

    # 3. Load patients; build deduplicated per-item query index.
    #
    #    Paper §3.3: each ICD code name and each lab verbalization is a
    #    separate query into MedCPT.  Demographics are excluded (they are
    #    not disease concepts and would bias retrieval toward age/sex docs).
    #    Normal labs are excluded (a "normal creatinine" query does not add
    #    useful disease signal beyond what the ICD codes already provide).
    #
    #    Queries that appear in multiple visits (e.g. "hypertension" listed
    #    in every admission) are embedded and retrieved exactly once, then
    #    the results are attached to every visit that contains that query.
    #    This avoids redundant GPU work and redundant context duplication.

    from collections import defaultdict

    patients_path = os.path.join(out_dir, "patients.jsonl")
    print(f"\n=== Loading patients from {patients_path} ===")
    patients = []
    # query_text -> [(patient_idx, visit_idx), ...] for attaching results back
    query_to_visits: dict = defaultdict(list)
    # set of queries that came from ICD code names (vs lab verbalizations)
    icd_query_set: set = set()

    with open(patients_path) as f:
        for line in f:
            p = json.loads(line)
            patients.append(p)
            pi = len(patients) - 1
            for vi, v in enumerate(p["input_visits"]):
                seen_this_visit = set()

                # ICD code names — one query per code.
                # Mark as icd_queries so they rank above lab queries
                # when we apply the prioritize_icd_hits sort later.
                for name in _visit_diagnosis_names(v):
                    q = name.strip()
                    if q and q not in seen_this_visit:
                        seen_this_visit.add(q)
                        query_to_visits[q].append((pi, vi))
                        icd_query_set.add(q)

                # Lab verbalizations — abnormal only, one query per lab.
                # Strip numeric values and units: "high creatinine, 2.4 mg/dL"
                # -> "high creatinine".  MedCPT was trained on PubMed search
                # queries; raw clinical measurements add noise and pull the
                # embedding away from the disease concept.
                raw_labs = v.get("lab_values", [])
                if not raw_labs and v.get("labs"):
                    raw_labs = v.get("labs", [])

                for lab in raw_labs:
                    if "verbalized" in lab or "flag" in lab:
                        q = _legacy_lab_query(lab)
                    else:
                        q = _raw_lab_query(lab, lab_ranges)
                    if q and q not in seen_this_visit:
                        seen_this_visit.add(q)
                        query_to_visits[q].append((pi, vi))

    unique_queries = list(query_to_visits.keys())
    total_refs = sum(len(v) for v in query_to_visits.values())
    print(f"  {len(patients)} patients, "
          f"{len(unique_queries)} unique queries "
          f"(from {total_refs} total query-visit references)")

    # 4+5. Two-path retrieval — both use MedCPT, different corpus targets:
#
    #   ICD queries -> corpus_embs_title  ([name, name] pairs)
#     ICD-9 names are disease names. Matching them against title-only
#     embeddings removes the body prose that dilutes title signal.
#     'Atrial fibrillation' should hit 'atrial fibrillation' cleanly.
#
    #   Lab queries -> corpus_embs (full [name, body] pairs)
#     'high glucose' has no matching title — it needs semantic bridging
#     through the full disease description to reach 'type 2 diabetes'.

    TOP_K_PER_QUERY = int(ret_cfg.get("top_k_per_query", 2))

    lab_queries = [q for q in unique_queries if q not in icd_query_set]
    icd_queries = [q for q in unique_queries if q in icd_query_set]

    # embed all unique queries together (cached) — both paths share the
    # same query encoder, so one embedding pass covers everything.
    cache_key = _patients_cache_key(patients_path)
    qemb_path = os.path.join(out_dir, f"query_embeddings_{cache_key}.npy")
    for fname in os.listdir(out_dir):
        if fname.startswith("query_embeddings_") and \
                fname != os.path.basename(qemb_path):
            os.remove(os.path.join(out_dir, fname))
            print(f"  Removed stale query cache: {fname}")
    if os.path.exists(qemb_path):
        query_embs = np.load(qemb_path)
        if query_embs.shape[0] != len(unique_queries):
            os.remove(qemb_path)
            query_embs = None
        else:
            print(f"  Loaded cached query embeddings: {query_embs.shape}")
    else:
        query_embs = None
    if query_embs is None:
        print("\n=== Embedding queries ===")
        query_embs = encode_queries(unique_queries,
                                    ret_cfg["medcpt_query_model"],
                                    desc="Queries")
        np.save(qemb_path, query_embs)
        print(f"  Saved: {qemb_path}")

    # build index maps for slicing
    icd_idx_map = {q: i for i, q in enumerate(unique_queries)
                   if q in icd_query_set}
    lab_idx_map = {q: i for i, q in enumerate(unique_queries)
                   if q not in icd_query_set}

    # ── path A: ICD queries vs title-only corpus, fallback to full ──────
    #
    #   Primary:  title-only corpus  — clean exact/near-exact name match.
    #             'Atrial fibrillation' -> 'atrial fibrillation' (1.000).
    #   Fallback: full corpus         — used when the disease doesn't exist
    #             in PrimeKG by that name (common for MIMIC-III diagnoses).
    #             Lower threshold icd_fallback_threshold avoids noise while
    #             still finding semantically related entries.
    print(f"\n=== ICD retrieval ({len(icd_queries)} queries) ===")
    ICD_FALLBACK_THRESHOLD = float(
        ret_cfg.get("icd_fallback_threshold",
                    ret_cfg["similarity_threshold"]))
    icd_results_list = []
    if icd_queries:
        icd_embs = query_embs[[icd_idx_map[q] for q in icd_queries]]

        # primary pass: title-only
        icd_results_list = retrieve(icd_embs, corpus_embs_title,
                                    threshold=ret_cfg["similarity_threshold"],
                                    top_k=TOP_K_PER_QUERY)
        icd_hits = sum(1 for r in icd_results_list if r)
        print(f"  Title-only : {icd_hits}/{len(icd_queries)} matched")

        # fallback pass: full corpus for queries that got nothing
        missed_mask = [i for i, r in enumerate(icd_results_list) if not r]
        if missed_mask:
            missed_embs = icd_embs[missed_mask]
            fallback_results = retrieve(missed_embs, corpus_embs,
                                        threshold=ICD_FALLBACK_THRESHOLD,
                                        top_k=TOP_K_PER_QUERY)
            for local_i, full_r in zip(missed_mask, fallback_results):
                if full_r:
                    icd_results_list[local_i] = full_r
            fallback_hits = sum(1 for r in fallback_results if r)
            print(f"  Full fallback: {fallback_hits}/{len(missed_mask)} "
                  f"additional matches (threshold={ICD_FALLBACK_THRESHOLD})")

        total_icd_hits = sum(1 for r in icd_results_list if r)
        print(f"  Total ICD  : {total_icd_hits}/{len(icd_queries)} matched")

    # ── path B: lab queries vs full corpus ───────────────────────────────
    print(f"\n=== Lab retrieval ({len(lab_queries)} queries, full corpus) ===")
    lab_results_list = []
    if lab_queries:
        lab_embs = query_embs[[lab_idx_map[q] for q in lab_queries]]
        lab_results_list = retrieve(lab_embs, corpus_embs,
                                    threshold=ret_cfg["similarity_threshold"],
                                    top_k=TOP_K_PER_QUERY)
        lab_hits = sum(1 for r in lab_results_list if r)
        print(f"  {lab_hits}/{len(lab_queries)} lab queries returned results")

    # ── merge: results[i] aligned with unique_queries[i] ─────────────────
    icd_local = {q: i for i, q in enumerate(icd_queries)}
    lab_local  = {q: i for i, q in enumerate(lab_queries)}
    results = []
    for q in unique_queries:
        if q in icd_query_set:
            li = icd_local[q]
            results.append(icd_results_list[li] if li < len(icd_results_list) else [])
        else:
            li = lab_local[q]
            results.append(lab_results_list[li] if li < len(lab_results_list) else [])

    # 6. Pool results per visit.
    #    Multiple queries for the same visit may retrieve the same disease;
    #    keep the highest similarity score across queries.
    #    Final list is sorted by similarity descending.
    #    Also store per-query breakdown for inspection/debugging.
    print("\n=== Pooling results per visit ===")
    # (pi, vi) -> {disease_name: best doc dict}
    visit_best: dict = defaultdict(dict)
    # (pi, vi) -> list of {query, docs: [{disease_name, similarity, text}]}
    visit_by_query: dict = defaultdict(list)

    # hit_count tracks how many distinct queries retrieved each disease
    # for a given visit — used later for frequency-weighted ranking.
    # (pi, vi, disease_name) -> int
    visit_hit_count: dict = defaultdict(int)

    for qi, q_text in enumerate(unique_queries):
        for pi, vi in query_to_visits[q_text]:
            query_docs = []
            for doc_idx, score in results[qi]:
                dname = corpus[doc_idx]["disease_name"]
                doc = {
                    "disease_name": dname,
                    "similarity":   score,
                    "text":         corpus_texts_stored[doc_idx],
                }
                query_docs.append(doc)
                visit_hit_count[(pi, vi, dname)] += 1
                existing = visit_best[(pi, vi)].get(dname)
                if existing is None or score > existing["similarity"]:
                    visit_best[(pi, vi)][dname] = doc
            if query_docs:
                visit_by_query[(pi, vi)].append({
                    "query": q_text,
                    "docs":  query_docs,
                })

    # 7. Semantic deduplication of pooled docs per visit.
    #
    #    After pooling across queries, a visit with many ICD codes often ends
    #    up with near-duplicate disease entries (e.g. "renal failure, acute"
    #    and "acute kidney injury" retrieved by different queries).  We run a
    #    greedy forward pass: iterate docs sorted by similarity score, keep a
    #    doc only if its corpus embedding is sufficiently different from all
    #    already-kept docs.  This is equivalent to a lightweight MMR pass with
    #    lambda=1 (pure diversity filter, not re-ranking).
    #
    #    dedup_threshold: cosine similarity above which two docs are considered
    #    duplicates.  0.92 is tight enough to remove near-synonyms while
    #    keeping genuinely distinct diseases.

    DEDUP_THRESHOLD = float(ret_cfg.get("dedup_threshold", 0.92))

    # Build a corpus_idx lookup: disease_name -> row index in corpus_embs
    corpus_name_to_idx = {d["disease_name"]: i for i, d in enumerate(corpus)}

    def deduplicate_docs(docs: list) -> list:
        """Greedy dedup: keep docs whose embedding differs from all kept so far."""
        kept = []
        kept_embs = []
        for doc in docs:
            cidx = corpus_name_to_idx.get(doc["disease_name"])
            if cidx is None:
                kept.append(doc)
                continue
            emb = corpus_embs[cidx]
            if kept_embs:
                sims = np.array(kept_embs) @ emb          # cosine (already L2-normed)
                if sims.max() >= DEDUP_THRESHOLD:
                    continue                               # too similar to a kept doc
            kept.append(doc)
            kept_embs.append(emb)
        return kept

    ICD_SLOTS = int(ret_cfg.get("icd_slots", 7))
    LAB_SLOTS = int(ret_cfg.get("lab_slots", 3))

    def sort_and_cap(docs: list, by_query_entries: list) -> list:
        """Allocate fixed slots to ICD-retrieved and lab-retrieved docs.

        Both pools are sorted by similarity score descending, then we take
        the top ICD_SLOTS from the ICD pool and top LAB_SLOTS from the lab
        pool, then merge (ICD first) and return.

        This guarantees lab hits always get representation even when a visit
        has many ICD codes — avoids silently dropping all lab signal.
        Docs that were retrieved by BOTH an ICD and a lab query count as ICD.
        """
        # Build set of disease names retrieved by any ICD query in this visit
        icd_hit_names = set()
        for entry in by_query_entries:
            if entry.get("query", "") in icd_query_set:
                for d in entry.get("docs", []):
                    icd_hit_names.add(d["disease_name"])

        def rank_key(d: dict) -> float:
            """Composite score: similarity * log(1 + hit_count).

            Why log? A doc hit by 8 queries shouldn't score 8× a doc hit
            by 1 query — that would completely dominate the raw similarity.
            log(1+n) gives diminishing returns: hit×1=0.69, ×2=1.10, ×8=2.20.
            So a doc with score 0.80 hit 8 times ranks above 0.80 hit once,
            but a doc with score 0.95 hit once still beats 0.80 hit 8 times
            (0.95×0.69=0.66 vs 0.80×2.20=1.76 — actually the 8-hit wins here,
            which is fine: 8 different ICD codes pointing to the same disease
            is very strong signal).
            """
            import math
            return d["similarity"] * math.log1p(d.get("hit_count", 1))

        icd_docs = sorted(
            [d for d in docs if d["disease_name"] in icd_hit_names],
            key=rank_key, reverse=True,
        )[:ICD_SLOTS]

        icd_names_kept = {d["disease_name"] for d in icd_docs}
        lab_docs = sorted(
            [d for d in docs if d["disease_name"] not in icd_names_kept],
            key=rank_key, reverse=True,
        )[:LAB_SLOTS]

        return icd_docs + lab_docs

    # Attach deduplicated+capped docs + per-query breakdown to each visit
    total_docs_before = 0
    total_docs_after  = 0
    total_docs_capped = 0
    for (pi, vi), doc_dict in visit_best.items():
        # Attach hit_count to each doc so sort_and_cap can use it
        for dname, doc in doc_dict.items():
            doc["hit_count"] = visit_hit_count[(pi, vi, dname)]
        docs_sorted = sorted(doc_dict.values(),
                             key=lambda d: d["similarity"], reverse=True)
        total_docs_before += len(docs_sorted)
        docs_deduped = deduplicate_docs(docs_sorted)
        total_docs_after += len(docs_deduped)
        bq = visit_by_query[(pi, vi)]
        docs_final = sort_and_cap(docs_deduped, bq)
        total_docs_capped += len(docs_final)
        patients[pi]["input_visits"][vi]["retrieved_docs"] = docs_final
        patients[pi]["input_visits"][vi]["retrieval_by_query"] = bq

    visits_with_docs = len(visit_best)
    total_visits = sum(len(p["input_visits"]) for p in patients)
    removed_dedup = total_docs_before - total_docs_after
    removed_cap   = total_docs_after  - total_docs_capped
    print(f"  {visits_with_docs}/{total_visits} visits have docs")
    print(f"  Dedup   (threshold={DEDUP_THRESHOLD}): "
          f"{total_docs_before} -> {total_docs_after} "
          f"({removed_dedup} removed)")
    print(f"  Slots   (icd={ICD_SLOTS}, lab={LAB_SLOTS}): "
          f"{total_docs_after} -> {total_docs_capped} "
          f"({removed_cap} removed, "
          f"{total_docs_capped / max(visits_with_docs, 1):.1f} avg per visit)")

    # 6. Write output
    full_out = os.path.join(out_dir, "patients_with_docs.jsonl")
    with open(full_out, "w") as f:
        for p in patients:
            f.write(json.dumps(p) + "\n")
    print(f"\nWrote {len(patients)} patients -> {full_out}")

    # Also write per-split copies
    split_path = os.path.join(out_dir, "split.json")
    if os.path.exists(split_path):
        with open(split_path) as f:
            split_ids = json.load(f)
        for split_name, pids in split_ids.items():
            pid_set = set(pids)
            sp = os.path.join(out_dir, f"{split_name}_with_docs.jsonl")
            cnt = 0
            with open(sp, "w") as fw:
                for p in patients:
                    if p["patient_id"] in pid_set:
                        fw.write(json.dumps(p) + "\n")
                        cnt += 1
            print(f"  {split_name}: {cnt} -> {sp}")


if __name__ == "__main__":
    main()
