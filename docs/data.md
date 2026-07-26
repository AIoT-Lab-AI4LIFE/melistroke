# Dataset Contract

tools/build_haced_dataset.py builds the leakage-audited stroke v2.1 cohort from MIMIC-IV and MIMIC-IV-Note. It uses visits strictly before each index admission, excludes notes after the index time, and applies follow-up masks at each horizon.

The output directory contains patients_multihorizon.jsonl, split.json, vocabularies, and an audit manifest. Each JSONL record contains patient and index identifiers, pre-index visits, labels for 7/30/90/180/365 days, per-horizon observation masks, and hard-negative metadata.

Hard-negative flags are derived only from pre-index target-like history and are used as ranking supervision, never as model input. Component flags are non-mutually exclusive. The builder reports candidate counts, written samples, subject counts, mask coverage, and leakage checks in its JSON summary.

The repository does not include MIMIC data. Users must obtain access from PhysioNet and place the raw tables locally before running the builder.
