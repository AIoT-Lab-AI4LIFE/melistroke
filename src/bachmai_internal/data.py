"""Clinical-only historical inputs and train-fitted multimodal representations."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from src.bachmai_recurrence.io import digest, instant, read_jsonl

NUMERIC = [
    "age_at_encounter_years",
    "systolic_bp",
    "diastolic_bp",
    "pulse",
    "temperature",
    "weight_kg",
    "height_cm",
    "spo2",
    "bmi_recorded",
    "nihss_admission",
    "gcs_admission",
    "mrs_premorbid",
    "mrs_discharge",
]
DESCRIPTIONS = [
    "Tuổi người bệnh",
    "Huyết áp tâm thu mmHg",
    "Huyết áp tâm trương mmHg",
    "Tần số mạch",
    "Nhiệt độ cơ thể",
    "Cân nặng kg",
    "Chiều cao cm",
    "Độ bão hòa oxy SpO2",
    "Chỉ số khối cơ thể BMI",
    "Điểm NIHSS lúc vào viện",
    "Điểm Glasgow lúc vào viện",
    "Điểm mRS trước đợt bệnh",
    "Điểm mRS lúc ra viện",
]
STATUS_NAMES = [
    "smoking",
    "alcohol",
    "antiplatelet",
    "anticoagulant",
    "statin",
    "ivt",
    "evt",
    "rehabilitation",
]
STATUS_VALUES = [
    "Use documented",
    "Former use documented",
    "Non-use reported",
    "Performed / prescribed documented",
    "Not performed explicitly",
    "Planned / recommended",
    "Mention; delivery unclear",
]

STATUS_NAMES_VI = {
    "smoking": "Hút thuốc lá",
    "alcohol": "Sử dụng rượu bia",
    "antiplatelet": "Thuốc chống kết tập tiểu cầu",
    "anticoagulant": "Thuốc chống đông",
    "statin": "Thuốc hạ lipid nhóm statin",
    "ivt": "Tiêu sợi huyết tĩnh mạch",
    "evt": "Lấy huyết khối cơ học",
    "rehabilitation": "Phục hồi chức năng",
}
STATUS_VALUES_VI = {
    "Use documented": "Ghi nhận có sử dụng",
    "Former use documented": "Ghi nhận đã từng sử dụng và đã ngừng",
    "Non-use reported": "Ghi rõ không sử dụng",
    "Performed / prescribed documented": "Ghi nhận đã thực hiện hoặc được kê",
    "Not performed explicitly": "Ghi rõ không thực hiện",
    "Planned / recommended": "Mới dự kiến hoặc khuyến nghị",
    "Mention; delivery unclear": "Được nhắc đến nhưng chưa rõ đã thực hiện",
}


def status_description(name, value):
    return STATUS_NAMES_VI[name] + ": " + STATUS_VALUES_VI[value]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def source_data(root):
    root = Path(root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Dataset incomplete")
    for name, checksum in manifest["artifact_sha256"].items():
        if digest(root / name) != checksum:
            raise ValueError("Dataset checksum mismatch: " + name)
    samples = list(
        read_jsonl(root / "tasks/history_to_current_recurrence/samples.jsonl")
    )
    needed = {e for s in samples for e in s["input_encounter_ids"]}
    canonical = {
        r["encounter_id"]: r
        for r in read_jsonl(root / "encounters.jsonl.gz")
        if r["encounter_id"] in needed
    }
    views = {
        r["encounter_id"]: r
        for r in read_jsonl(root / "feature_views/history_completed.jsonl.gz")
        if r["encounter_id"] in needed
    }
    ids = sorted(needed)
    pos = {e: i for i, e in enumerate(ids)}
    visits = []
    for eid in ids:
        m = views[eid]["modalities"]
        numbers = {}
        concepts = set()
        descriptions = {}
        texts = []
        seen = set()
        age = m["demographics"].get("age_at_encounter_years")
        if age is not None:
            numbers["age_at_encounter_years"] = float(age)
        for block in ("vital_signs_and_anthropometrics", "neurological_assessments"):
            for r in m[block]["records"]:
                if r.get("name") in NUMERIC and isinstance(
                    r.get("value"), (int, float)
                ):
                    numbers.setdefault(r["name"], set()).add(float(r["value"]))
        for k, v in list(numbers.items()):
            if isinstance(v, set):
                numbers[k] = next(iter(v)) if len(v) == 1 else None
        for r in m["diagnoses"]["records"]:
            for code in r.get("codes", []):
                c = code.upper().strip().split(".")[0][:3]
                if c:
                    concepts.add(c)
                if c and len(r.get("codes", [])) == 1 and r.get("display_text"):
                    descriptions[c] = r["display_text"]
        for block in (
            "clinical_notes",
            "clinical_history",
            "imaging",
            "laboratory_results",
            "electrocardiography",
        ):
            for r in m[block]["records"]:
                text = (r.get("text") or r.get("report_text") or "").strip()
                if text and text not in seen:
                    texts.append(text)
                    seen.add(text)
        states = {}
        for block in (
            "lifestyle_and_function",
            "medications",
            "procedures_and_interventions",
        ):
            for r in m[block]["records"]:
                if r.get("name") in STATUS_NAMES:
                    states.setdefault(r["name"], set()).add(r.get("status", "Unknown"))
        visits.append(
            {
                "codes": sorted(concepts),
                "numbers": numbers,
                "sex": m["demographics"].get("recorded_sex", "unknown"),
                "states": {k: sorted(v) for k, v in states.items()},
                "text": "\n".join(texts),
                "descriptions": descriptions,
            }
        )
    sequences = []
    times = []
    innovation_masks = []
    reordered = 0
    pairs = set()
    for s in samples:
        target = s["target_encounter_id"]
        index = instant(s["index_time"])
        ends = []
        starts = []
        sequence = []
        if target in s["input_encounter_ids"]:
            raise ValueError("Target is in historical inputs")
        for eid in s["input_encounter_ids"]:
            r = canonical[eid]
            start = instant(r["encounter"]["start_time"])
            end = instant(r["encounter"]["end_time"])
            if (
                r["patient_id"] != s["patient_id"]
                or not start
                or not end
                or not start <= end < index
            ):
                raise ValueError("Invalid history chronology")
            ends.append(end)
            starts.append(start)
            sequence.append(pos[eid])
        if ends != sorted(ends):
            reordered += 1
        order = sorted(
            range(len(sequence)), key=lambda i: (ends[i], starts[i], sequence[i])
        )
        sequence = [sequence[i] for i in order]
        starts = [starts[i] for i in order]
        ends = [ends[i] for i in order]
        sequences.append(sequence)
        times.append([(t - ends[0]).total_seconds() / 86400 for t in ends])
        innovation_masks.append(
            [False] + [ends[i - 1] < starts[i] for i in range(1, len(sequence))]
        )
        pairs.update(pairwise(sequence))
    return {
        "visits": visits,
        "visit_ids": ids,
        "sequences": sequences,
        "times": times,
        "innovation_masks": innovation_masks,
        "reordered_by_completion": reordered,
        "y": np.array([s["label"] for s in samples], int),
        "groups": np.array([s["patient_id"] for s in samples]),
        "sample_ids": np.array([s["sample_id"] for s in samples]),
        "manifest_sha256": digest(root / "dataset_manifest.json"),
        "samples": samples,
        "pairs": sorted(pairs),
    }


def build_note_cache(data, cfg, path):
    """All tokens are encoded; segment means remain separate for query attention."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    desc = set(DESCRIPTIONS + [f"Giới tính {s}" for s in ["nam", "nữ", "không rõ"]])
    for v in data["visits"]:
        desc.update(v["descriptions"].values())
        desc.update("Chẩn đoán ICD-10 " + c for c in v["codes"])
    desc.update(status_description(n, v) for n in STATUS_NAMES for v in STATUS_VALUES)
    desc = sorted(desc)
    snapshot = Path(
        snapshot_download(
            cfg["pretrained_model"],
            revision=cfg["model_revision"],
            local_files_only=True,
        )
    )
    model_hashes = {p.name: digest(p) for p in snapshot.iterdir() if p.is_file()}
    identity = {
        "manifest": data["manifest_sha256"],
        "model": cfg["pretrained_model"],
        "revision": cfg["model_revision"],
        "projection_dim": cfg["note_dim"],
        "max_length": cfg["max_length"],
        "encoder_protocol_sha256": hashlib.sha256(
            inspect.getsource(build_note_cache).encode()
        ).hexdigest(),
        "projection_seed": cfg["seed"],
        "text_sha256": hashlib.sha256(
            json.dumps(
                [v["text"] for v in data["visits"]] + desc, ensure_ascii=False
            ).encode()
        ).hexdigest(),
        "checkpoint_hashes": model_hashes,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (path / "metadata.json").exists():
        meta = json.loads((path / "metadata.json").read_text())
        if meta["key"] != key or digest(path / "notes.npz") != meta["sha256"]:
            raise ValueError("Incompatible note cache")
        return dict(np.load(path / "notes.npz")), meta
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    rng = np.random.default_rng(cfg["seed"])
    project = np.linalg.qr(
        rng.normal(size=(model.config.hidden_size, cfg["note_dim"]))
    )[0].astype("float32")
    # Descriptions are immutable lookup text, not a vocabulary fitted using held-out frequencies.
    texts = [v["text"] for v in data["visits"]] + desc
    budget = cfg["max_length"] - tok.num_special_tokens_to_add(pair=False)
    pieces = []
    counts = []
    for i, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        chunks = [ids[k : k + budget] for k in range(0, len(ids), budget)]
        counts.append(len(chunks))
        pieces.extend(
            (i, max(1, len(c)), tok.build_inputs_with_special_tokens(c)) for c in chunks
        )
    vectors = [[] for _ in texts]
    weights = [[] for _ in texts]
    print(
        "Encoding",
        len(texts),
        "texts in",
        len(pieces),
        "segments; no truncation",
        flush=True,
    )
    with torch.inference_mode():
        for k in range(0, len(pieces), cfg["embedding_batch_size"]):
            batch = pieces[k : k + cfg["embedding_batch_size"]]
            x = tok.pad(
                {"input_ids": [p[2] for p in batch]}, padding=True, return_tensors="pt"
            ).to(device)
            h = model(**x).last_hidden_state
            mask = x["attention_mask"][..., None]
            pooled = ((h * mask).sum(1) / mask.sum(1)).cpu().numpy() @ project
            for (i, w, _), v in zip(batch, pooled, strict=True):
                vectors[i].append(v)
                weights[i].append(w)
            if k % (cfg["embedding_batch_size"] * 150) == 0:
                print("Encoded", k, "/", len(pieces), flush=True)
    n = len(data["visits"])
    c = max(1, max(counts[:n]))
    d = cfg["note_dim"]
    chunks = np.zeros((n, c, d), np.float32)
    mask = np.zeros((n, c), bool)
    mass = np.zeros((n, c), np.float32)
    for i in range(n):
        if vectors[i]:
            chunks[i, : len(vectors[i])] = vectors[i]
            mask[i, : len(vectors[i])] = True
            mass[i, : len(vectors[i])] = weights[i]
    semantic = np.stack(
        [
            np.average(vectors[n + i], axis=0, weights=weights[n + i])
            for i in range(len(desc))
        ]
    ).astype("float32")
    temp = path / "notes.tmp.npz"
    np.savez_compressed(temp, chunks=chunks, mask=mask, mass=mass, semantics=semantic)
    os.replace(temp, path / "notes.npz")
    meta = {
        "key": key,
        **identity,
        "description_texts": desc,
        "segments": sum(counts[:n]),
        "visits": n,
        "truncated_visits": 0,
        "max_segments_per_visit": c,
        "pooling": "Frozen token means per segment; fixed orthogonal projection shared across all methods; attention retains separate segments",
        "sha256": digest(path / "notes.npz"),
    }
    save_json(path / "metadata.json", meta)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"chunks": chunks, "mask": mask, "mass": mass, "semantics": semantic}, meta


class FoldFeatures:
    """Vocabulary/scaling fit on unique input visits of training patients only."""

    def __init__(self, data, cache, meta, train, cfg):
        self.train_samples = np.asarray(train)
        self.train_visits = sorted({e for i in train for e in data["sequences"][i]})
        self.train_patients = sorted(set(data["groups"][train]))
        counts = Counter(
            c for e in self.train_visits for c in data["visits"][e]["codes"]
        )
        self.codes = [
            c for c, n in sorted(counts.items(), key=lambda q: (-q[1], q[0])) if n >= 2
        ][: cfg["max_codes"]]
        self.numeric = (
            NUMERIC
            + [f"{n}::{v}" for n in STATUS_NAMES for v in STATUS_VALUES]
            + ["sex_male", "sex_female", "sex_unknown"]
        )
        self.descriptions = (
            DESCRIPTIONS
            + [status_description(n, v) for n in STATUS_NAMES for v in STATUS_VALUES]
            + ["Giới tính nam", "Giới tính nữ", "Giới tính không rõ"]
        )
        n = len(data["visits"])
        raw = np.full((n, len(self.numeric)), np.nan, np.float32)
        for i, v in enumerate(data["visits"]):
            for j, k in enumerate(NUMERIC):
                if v["numbers"].get(k) is not None:
                    raw[i, j] = v["numbers"][k]
            j = len(NUMERIC)
            for name in STATUS_NAMES:
                st = set(v["states"].get(name, []))
                valid = bool(st.intersection(STATUS_VALUES))
                for value in STATUS_VALUES:
                    if valid:
                        raw[i, j] = float(value in st)
                    j += 1
            raw[i, -3:] = [float(v["sex"] == s) for s in ["male", "female", "unknown"]]
        # Drop entirely unobserved numerical/status variables based on training visits.
        self.active = np.flatnonzero(np.isfinite(raw[self.train_visits]).any(0))
        raw = raw[:, self.active]
        self.numeric = [self.numeric[i] for i in self.active]
        self.descriptions = [self.descriptions[i] for i in self.active]
        means = []
        stds = []
        for j in range(raw.shape[1]):
            val = raw[self.train_visits, j]
            val = val[np.isfinite(val)]
            means.append(float(val.mean()) if len(val) else 0)
            stds.append(max(float(val.std()), 1e-3) if len(val) else 1)
        self.mean = np.array(means, np.float32)
        self.std = np.array(stds, np.float32)
        mask = np.isfinite(raw)
        z = np.where(mask, (raw - self.mean) / self.std, 0).astype(np.float32)
        # Keep continuous values bounded without learning bounds from evaluation patients.
        z = np.clip(z, -10, 10)
        icd = np.zeros((n, len(self.codes) + 1), np.float32)
        ci = {c: i for i, c in enumerate(self.codes)}
        for i, v in enumerate(data["visits"]):
            for c in v["codes"]:
                icd[i, ci.get(c, len(self.codes))] = 1
        self.feature_names = (
            ["icd::" + c for c in self.codes + ["OTHER"]]
            + ["omr::" + s for s in self.numeric]
            + ["omr_mask::" + s for s in self.numeric]
        )
        self.visit_struct = np.column_stack((icd, z, mask.astype(np.float32)))
        descriptions = []
        for c in self.codes:
            options = Counter(
                data["visits"][e]["descriptions"].get(c)
                for e in self.train_visits
                if c in data["visits"][e]["codes"]
            )
            options.pop(None, None)
            descriptions.append(
                options.most_common(1)[0][0] if options else "Chẩn đoán ICD-10 " + c
            )
        # OTHER has no clinical identity; it gets a zero semantic reference and is declared.
        lookup = {s: i for i, s in enumerate(meta["description_texts"])}
        semantic = np.stack(
            [cache["semantics"][lookup[s]] for s in descriptions]
            + [np.zeros(cfg["note_dim"])]
            + [cache["semantics"][lookup[s]] for s in self.descriptions]
        ).astype(np.float32)
        self.variable_semantics = semantic
        self.visit_values = np.column_stack((icd, z))
        self.visit_observed = np.column_stack(
            (np.ones_like(icd), mask.astype(np.float32))
        )
        self.code_dim = icd.shape[1]
        self.num_dim = z.shape[1]
        w = cache["mass"]
        self.visit_note = (cache["chunks"] * w[..., None]).sum(1) / w.sum(1).clip(1)[
            :, None
        ]
        self.chunks = cache["chunks"]
        self.chunk_mask = cache["mask"]
        self.chunk_mass = cache["mass"]
        # Fixed content targets: observed numerical values/masks and immutable note means.
        self.visit_anchor = np.column_stack(
            (self.visit_struct, self.visit_note)
        ).astype(np.float32)
        self.visit_anchor_valid = np.column_stack(
            (
                np.ones_like(icd),
                mask.astype(np.float32),
                np.ones_like(z),
                np.repeat(cache["mask"].any(1)[:, None], cfg["note_dim"], axis=1),
            )
        ).astype(np.float32)
        self.sequences = data["sequences"]
        self.times = data["times"]
        self.innovation_masks = data.get(
            "innovation_masks",
            [[False] + [True] * (len(s) - 1) for s in self.sequences],
        )
        self.max_visits = max(map(len, self.sequences))
        self.ids = data["sample_ids"]
        self.y = data["y"]
        self.groups = data["groups"]
        self.base = {}
        self._assemble()

    def _assemble(self):
        n = len(self.sequences)
        t = self.max_visits
        for name, visit in [
            ("struct", self.visit_struct),
            ("values", self.visit_values),
            ("observed", self.visit_observed),
            ("anchor", self.visit_anchor),
            ("anchor_valid", self.visit_anchor_valid),
            ("note_mean", self.visit_note),
        ]:
            a = np.zeros((n, t, *visit.shape[1:]), dtype=visit.dtype)
            for i, seq in enumerate(self.sequences):
                a[i, : len(seq)] = visit[seq]
            self.base[name] = torch.from_numpy(a)
        lengths = np.array(list(map(len, self.sequences)))
        mask = np.arange(t)[None, :] < lengths[:, None]
        times = np.zeros((n, t), np.float32)
        for i, row in enumerate(self.times):
            times[i, : len(row)] = row
        dt = np.zeros_like(times)
        dt[:, 1:] = np.maximum(0, np.diff(times, axis=1)) * mask[:, 1:]
        innovation_mask = np.zeros_like(mask)
        for i, row in enumerate(self.innovation_masks):
            innovation_mask[i, : len(row)] = row
        self.base.update(
            lengths=torch.from_numpy(lengths),
            mask=torch.from_numpy(mask),
            times=torch.from_numpy(times),
            dt=torch.from_numpy(dt),
            innovation_mask=torch.from_numpy(innovation_mask),
        )
        self.base["static"] = self.base["struct"][
            torch.arange(n), torch.from_numpy(lengths - 1)
        ]
        self.visit_index = np.zeros((n, t), np.int64)
        for i, seq in enumerate(self.sequences):
            self.visit_index[i, : len(seq)] = seq

    def batch(self, indices, mode="multimodal"):
        batch = {k: v[indices] for k, v in self.base.items()}
        rows = np.asarray(indices)
        t = int(batch["lengths"].max())
        for key, value in list(batch.items()):
            if (
                key not in {"lengths", "static", "prefix_ids", "prefix_mask"}
                and value.ndim >= 2
            ):
                batch[key] = value[:, :t]
        visit_ids = self.visit_index[rows, :t]
        if mode == "multimodal":
            chunk_mask = (
                self.chunk_mask[visit_ids] & batch["mask"][:, :t].numpy()[..., None]
            )
            width = max(1, int(chunk_mask.sum(-1).max()))
            batch["chunks"] = torch.from_numpy(self.chunks[visit_ids, :width])
            batch["chunk_mask"] = torch.from_numpy(chunk_mask[..., :width])
            batch["chunk_mass"] = (
                torch.from_numpy(self.chunk_mass[visit_ids, :width])
                * batch["chunk_mask"]
            )
        else:
            batch["chunks"] = torch.zeros(
                (len(rows), t, 1, self.chunks.shape[-1]), dtype=torch.float32
            )
            batch["chunk_mask"] = torch.zeros((len(rows), t, 1), dtype=torch.bool)
            batch["chunk_mass"] = torch.zeros((len(rows), t, 1), dtype=torch.float32)
        if mode == "structured":
            batch["note_mean"] = torch.zeros_like(batch["note_mean"])
            batch["anchor"] = torch.cat((batch["struct"], batch["note_mean"]), dim=-1)
            batch["anchor_valid"] = batch["anchor_valid"].clone()
            batch["anchor_valid"][..., -self.visit_note.shape[-1] :] = 0
        return batch
