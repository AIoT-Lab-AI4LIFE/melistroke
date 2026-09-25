"""Checkpoint loading helpers for HACED transfer/evaluation.

The stroke checkpoint in ``results/sequence_stroke_v2_1_haced_rank`` was
trained with the earlier HACED-Rank attention module.  Its learned attention
weights are identical to the current HACED module, but used the historical
parameter names ``Wq/Wk/Wv`` instead of ``query/key/value``.  HACED-Rank also
stored an auxiliary ``hazard_head`` which is not part of the current BCE
inference/training graph.  This module makes that narrow, auditable
compatibility conversion explicit instead of silently using ``strict=False``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def state_dict_from_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract a model state dict from supported checkpoint containers."""

    if isinstance(checkpoint, Mapping):
        if isinstance(checkpoint.get("model"), Mapping):
            return dict(checkpoint["model"])
        if isinstance(checkpoint.get("model_state_dict"), Mapping):
            return dict(checkpoint["model_state_dict"])
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            return dict(checkpoint)
    raise ValueError(
        "Unsupported checkpoint format. Expected a dict with key 'model' or "
        "'model_state_dict'."
    )


def load_haced_checkpoint(
    model: torch.nn.Module,
    checkpoint: Any,
    *,
    strict: bool = True,
    allow_horizon_prefix: bool = False,
) -> dict[str, list[str]]:
    """Load a HACED checkpoint and report any explicit compatibility changes.

    The loader applies only the audited HACED-Rank name conversion and, when
    explicitly enabled, truncates an ordered horizon-embedding prefix. It
    still performs a strict load after conversion, so every other changed
    shape or missing current-model parameter fails loudly.
    """

    raw_state = state_dict_from_checkpoint(checkpoint)
    current_keys = set(model.state_dict())
    mapped_state: dict[str, torch.Tensor] = {}
    renamed: list[str] = []
    ignored: list[str] = []
    adapted: list[str] = []

    attention_names = {
        "note_attn_pool.Wq": "note_attn_pool.query",
        "note_attn_pool.Wk": "note_attn_pool.key",
        "note_attn_pool.Wv": "note_attn_pool.value",
    }
    for key, value in raw_state.items():
        new_key = key
        for old_prefix, new_prefix in attention_names.items():
            if key == old_prefix or key.startswith(old_prefix + "."):
                candidate = new_prefix + key[len(old_prefix) :]
                if candidate in current_keys:
                    new_key = candidate
                    renamed.append(f"{key}->{candidate}")
                break

        if new_key not in current_keys:
            # HACED-Rank's auxiliary hazard head is intentionally absent from
            # the current masked multi-horizon BCE model.  No other unexpected
            # key is accepted.
            if key == "hazard_head" or key.startswith("hazard_head."):
                ignored.append(key)
                continue
            if strict:
                raise RuntimeError(
                    f"Checkpoint has unexpected HACED parameter '{key}'. "
                    "This is not a supported architecture conversion."
                )
            ignored.append(key)
            continue

        expected = model.state_dict()[new_key]
        if tuple(value.shape) != tuple(expected.shape):
            # The post-discharge task has supported labels only for 7/30/90d,
            # whereas the source MIMIC-IV checkpoint also learned 180/365d
            # horizon embeddings. An explicit opt-in retains the ordered
            # prefix and drops only unsupported later horizon rows. All other
            # tensor mismatches remain fatal.
            is_horizon_prefix = (
                allow_horizon_prefix
                and new_key == "evidence.horizon_embed.weight"
                and value.ndim == 2
                and expected.ndim == 2
                and value.shape[1] == expected.shape[1]
                and value.shape[0] > expected.shape[0]
            )
            if not is_horizon_prefix:
                raise RuntimeError(
                    f"Checkpoint shape mismatch for '{new_key}': "
                    f"checkpoint={tuple(value.shape)} model={tuple(expected.shape)}"
                )
            original_shape = tuple(value.shape)
            value = value[: expected.shape[0]].contiguous()
            adapted.append(
                f"{new_key}:{original_shape}->{tuple(value.shape)} (ordered horizon prefix)"
            )
        mapped_state[new_key] = value

    missing = sorted(current_keys - set(mapped_state))
    if strict and missing:
        raise RuntimeError(
            "Checkpoint is missing current HACED parameters: "
            + ", ".join(missing[:12])
            + (" ..." if len(missing) > 12 else "")
        )

    model.load_state_dict(mapped_state, strict=strict)
    return {"renamed": renamed, "ignored": ignored, "missing": missing, "adapted": adapted}


def load_haced_transfer_checkpoint(
    model: torch.nn.Module,
    checkpoint: Any,
    *,
    source_num_icd_codes: int,
    target_num_icd_codes: int,
    num_lab_items: int,
    demo_input_dim: int,
    source_lab_mean: np.ndarray | list[float],
    source_lab_std: np.ndarray | list[float],
    target_lab_mean: np.ndarray | list[float],
    target_lab_std: np.ndarray | list[float],
    strict: bool = True,
    allow_horizon_prefix: bool = False,
) -> dict[str, list[str]]:
    """Load a source HACED checkpoint into the hybrid internal feature space.

    The source and target models share every parameter except the input width of
    ``struct_enc.visit_proj``.  Target residual ICD columns are zero-initialised,
    while the source OTHER column is moved to the target's final ICD position.
    Lab columns are transformed analytically so switching from source-domain to
    target-fold z-normalisation preserves the source model's raw-value response:

    ``z_source = (std_target/std_source) * z_target
                  + (mean_target-mean_source)/std_source``.

    The constant term is added to the corresponding lab-mask weight, not the
    global bias, because it must apply only when that lab is observed.
    """

    source_num_icd_codes = int(source_num_icd_codes)
    target_num_icd_codes = int(target_num_icd_codes)
    num_lab_items = int(num_lab_items)
    demo_input_dim = int(demo_input_dim)
    if source_num_icd_codes < 2 or target_num_icd_codes < source_num_icd_codes:
        raise ValueError(
            "Hybrid transfer requires target ICD width >= source width (including OTHER): "
            f"source={source_num_icd_codes} target={target_num_icd_codes}"
        )

    raw_state = state_dict_from_checkpoint(checkpoint)
    key = "struct_enc.visit_proj.weight"
    if key not in raw_state:
        raise RuntimeError(f"Checkpoint is missing transfer-critical parameter: {key}")
    old_weight = raw_state[key]
    current_weight = model.state_dict().get(key)
    if current_weight is None:
        raise RuntimeError(f"Current model is missing transfer-critical parameter: {key}")
    expected_old_width = source_num_icd_codes + 2 * num_lab_items + demo_input_dim
    expected_new_width = target_num_icd_codes + 2 * num_lab_items + demo_input_dim
    if old_weight.ndim != 2 or old_weight.shape[1] != expected_old_width:
        raise RuntimeError(
            f"Unexpected source visit projection shape {tuple(old_weight.shape)}; "
            f"expected input width {expected_old_width}."
        )
    if current_weight.ndim != 2 or current_weight.shape[1] != expected_new_width:
        raise RuntimeError(
            f"Unexpected target visit projection shape {tuple(current_weight.shape)}; "
            f"expected input width {expected_new_width}."
        )
    if old_weight.shape[0] != current_weight.shape[0]:
        raise RuntimeError(
            "Source and target structured embedding widths differ: "
            f"source={old_weight.shape[0]} target={current_weight.shape[0]}"
        )

    source_mean = np.asarray(source_lab_mean, dtype=np.float64)
    source_std = np.asarray(source_lab_std, dtype=np.float64)
    target_mean = np.asarray(target_lab_mean, dtype=np.float64)
    target_std = np.asarray(target_lab_std, dtype=np.float64)
    expected_stats_shape = (num_lab_items,)
    for name, values in (
        ("source_lab_mean", source_mean), ("source_lab_std", source_std),
        ("target_lab_mean", target_mean), ("target_lab_std", target_std),
    ):
        if values.shape != expected_stats_shape:
            raise ValueError(f"{name} has shape {values.shape}; expected {expected_stats_shape}")
    source_std = source_std.copy(); target_std = target_std.copy()
    source_std[source_std < 1e-6] = 1.0
    target_std[target_std < 1e-6] = 1.0
    scale = target_std / source_std
    offset = (target_mean - source_mean) / source_std

    new_weight = old_weight.new_zeros(current_weight.shape)
    source_specific_count = source_num_icd_codes - 1
    source_other = source_num_icd_codes - 1
    target_other = target_num_icd_codes - 1
    new_weight[:, :source_specific_count] = old_weight[:, :source_specific_count]
    new_weight[:, target_other] = old_weight[:, source_other]

    old_lab_start = source_num_icd_codes
    new_lab_start = target_num_icd_codes
    scale_tensor = old_weight.new_tensor(scale).unsqueeze(0)
    offset_tensor = old_weight.new_tensor(offset).unsqueeze(0)
    old_lab_value = old_weight[:, old_lab_start:old_lab_start + num_lab_items]
    old_lab_mask = old_weight[:, old_lab_start + num_lab_items:old_lab_start + 2 * num_lab_items]
    new_weight[:, new_lab_start:new_lab_start + num_lab_items] = old_lab_value * scale_tensor
    new_weight[:, new_lab_start + num_lab_items:new_lab_start + 2 * num_lab_items] = (
        old_lab_mask + old_lab_value * offset_tensor
    )
    old_demo_start = old_lab_start + 2 * num_lab_items
    new_demo_start = new_lab_start + 2 * num_lab_items
    new_weight[:, new_demo_start:new_demo_start + demo_input_dim] = old_weight[
        :, old_demo_start:old_demo_start + demo_input_dim
    ]

    patched = dict(raw_state)
    patched[key] = new_weight
    result = load_haced_checkpoint(
        model,
        {"model": patched},
        strict=strict,
        allow_horizon_prefix=allow_horizon_prefix,
    )
    result["adapted"].extend([
        f"{key}:{tuple(old_weight.shape)}->{tuple(new_weight.shape)}",
        f"lab_affine:{num_lab_items}",
        f"icd_residual_columns:{target_num_icd_codes-source_num_icd_codes}",
    ])
    return result
