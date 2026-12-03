"""Train-only graph/variable/token views, without modifying legacy tokenizers."""

from __future__ import annotations

import numpy as np
import torch

from src.baselines.graph_builder import build_adjacency_matrix_from_batches
from src.baselines.gt_behrt import GTBEHRTVisitTokenizer
from src.baselines.kedgn import KEDGNFeatureAdapter


def prepare_native(features, name):
    features.native_info = {}
    if name == "ode_gat":
        features.native_info["adjacency"] = build_adjacency_matrix_from_batches(
            [features.visit_struct[features.train_visits]],
            features.visit_struct.shape[1],
            threshold=0.3,
        )
    elif name == "gt_behrt":
        encoder = GTBEHRTVisitTokenizer(
            features.feature_names,
            [],
            max_nodes_per_visit=features.visit_values.shape[1] + 1,
            num_value_bins=4,
        )
        encoder.fit(
            features.visit_struct[features.train_visits, None, :],
            np.ones(len(features.train_visits), int),
        )
        rows = [
            encoder.encode_sequence(
                features.base["struct"][i].numpy(),
                len(s),
                times_days=np.asarray(features.times[i]),
            )
            for i, s in enumerate(features.sequences)
        ]
        for k in rows[0]:
            features.base[k] = torch.from_numpy(np.stack([r[k] for r in rows]))
        features.native_info = {
            "vocab_size": encoder.vocab_size,
            "quantile_edges": encoder.value_bin_edges,
            "encoder": encoder,
        }
    elif name == "kedgn":
        encoder = KEDGNFeatureAdapter(
            features.feature_names, normalize_continuous=False, time_scale=365
        )
        encoder.fit(
            features.visit_struct[features.train_visits, None, :],
            np.ones(len(features.train_visits), int),
        )
        rows = [
            encoder.transform_sequence(
                features.base["struct"][i].numpy(),
                len(s),
                times_days=np.asarray(features.times[i]),
            )
            for i, s in enumerate(features.sequences)
        ]
        for target, source in [
            ("kv", "values"),
            ("km", "observed_mask"),
            ("ka", "avg_interval"),
            ("kt", "times"),
        ]:
            features.base[target] = torch.from_numpy(
                np.stack([r[source] for r in rows])
            )
        features.native_info = {
            "num_variables": encoder.num_variables,
            "semantics": torch.from_numpy(features.variable_semantics),
            "encoder": encoder,
        }
    elif name == "ethos":
        # The model core is the repository causal ETHOS LM. This adapter emits
        # observed clinical tokens and explicit MISSING tokens, never labels.
        values = features.visit_values
        observed = features.visit_observed
        quantiles = {}
        for j in range(features.code_dim, values.shape[1]):
            rows = [r for r in features.train_visits if observed[r, j] > 0.5]
            quantiles[j] = (
                np.unique(np.quantile(values[rows, j], [0.25, 0.5, 0.75]))
                if rows
                else np.array([])
            )
        vocab = {"PAD": 0, "BOS": 1, "VISIT": 2}

        def add(s):
            if s not in vocab:
                vocab[s] = len(vocab)

        for j in range(features.code_dim):
            add(f"CODE_{j}")
        for j, edges in quantiles.items():
            for q in range(len(edges) + 1):
                add(f"VAR_{j}_BIN_{q}")
            add(f"VAR_{j}_MISSING")
        for j in range(8):
            add(f"DT_{j}")
        sequences = []
        for i, seq in enumerate(features.sequences):
            tokens = [vocab["BOS"]]
            for t, e in enumerate(seq):
                tokens.extend(
                    [
                        vocab["VISIT"],
                        vocab[
                            "DT_"
                            + str(
                                np.searchsorted(
                                    [1, 7, 30, 90, 180, 365, 730],
                                    features.base["dt"][i, t].item(),
                                )
                            )
                        ],
                    ]
                )
                tokens.extend(
                    vocab[f"CODE_{j}"]
                    for j in range(features.code_dim)
                    if values[e, j] > 0.5
                )
                for j, edges in quantiles.items():
                    key = (
                        f"VAR_{j}_BIN_{np.searchsorted(edges, values[e, j])}"
                        if observed[e, j] > 0.5
                        else f"VAR_{j}_MISSING"
                    )
                    tokens.append(vocab[key])
            sequences.append(tokens)
        max_len = max(map(len, sequences))
        ids = np.zeros((len(sequences), max_len), np.int64)
        mask = np.zeros_like(ids)
        for i, s in enumerate(sequences):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        features.base["prefix_ids"] = torch.from_numpy(ids)
        features.base["prefix_mask"] = torch.from_numpy(mask)
        features.native_info = {
            "vocab_size": len(vocab),
            "max_seq_len": max_len,
            "vocab": vocab,
            "quantile_edges": quantiles,
            "truncated": 0,
        }
    return features
