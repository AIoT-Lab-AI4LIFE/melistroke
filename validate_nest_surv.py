"""Offline validator for NEST-Surv (no data / no Longformer download required).

Run:  python validate_nest_surv.py

Checks, in order:
  1. Model builds and forwards; output keys/shapes are pipeline-compatible.
  2. Proposition 1 (exact): the chronic ring is empty at the shortest horizon,
     so z_chronic[:, 0] == 0 and the chronic gate mass at h=0 is ~0.
  3. Bottleneck faithfulness: zeroing the chronic stream changes z_interval only
     where the ring is active (i.e. not at the shortest horizon).
  4. Learnable recency radii receive gradients and stay monotone.
  5. Survival head yields horizon-monotone cumulative risk.
  6. Every ablation switch builds + forwards + backprops.
  7. Every experiment in all three task configs builds via build_carer_model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "sequence" / "carer-pipeline"))

from models.nest_surv import NESTSurvCARERModel  # noqa: E402
from src.sequence.carer_benchmark import build_carer_model  # noqa: E402
from src.sequence.multihorizon import resolve_horizon_keys  # noqa: E402

B, T, K = 4, 5, 5
NUM_CODES, NUM_LABS, DEMO, HID = 32, 15, 8, 64
HORIZONS = [7, 30, 90, 180, 365]
_FAILS: list[str] = []


def check(name: str, cond: bool) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        _FAILS.append(name)


def make_batch() -> dict:
    recency = torch.tensor([[400.0, 200.0, 60.0, 10.0, 0.0]]).repeat(B, 1)
    vm = torch.ones(B, T, dtype=torch.bool)
    vm[0, :2] = False
    return {
        "icd_seq": (torch.rand(B, T, NUM_CODES) > 0.8).float(),
        "lab_seq": torch.randn(B, T, NUM_LABS),
        "lab_mask": (torch.rand(B, T, NUM_LABS) > 0.5).float(),
        "time_intervals": recency.unsqueeze(-1),
        "visit_mask": vm,
        "demo": torch.randn(B, DEMO),
        "target_like_features": (torch.rand(B, T, 6) > 0.7).float(),
        "has_any_note": torch.ones(B),
    }


def build(**kw) -> NESTSurvCARERModel:
    return NESTSurvCARERModel(
        num_icd_codes=NUM_CODES, num_lab_items=NUM_LABS, demo_input_dim=DEMO,
        num_classes=K, embed_dim=32, hidden_dim=HID, dropout=0.1,
        use_notes=False, max_visits=T, horizon_days=HORIZONS, hist_feature_dim=6, **kw,
    )


def main() -> int:
    torch.manual_seed(0)
    b = make_batch()

    print("== 1. shapes / pipeline compatibility ==")
    m = build(prediction_head="bce").eval()
    with torch.no_grad():
        out = m(b)
    check("logits (B,K)", tuple(out["logits"].shape) == (B, K))
    check("interval_hazard (B,K)", tuple(out["interval_hazard"].shape) == (B, K))
    check("stream_gate (B,K,3)", tuple(out["stream_gate"].shape) == (B, K, 3))
    check("gate rows sum to 1", torch.allclose(out["stream_gate"].sum(-1), torch.ones(B, K), atol=1e-4))
    for key in ("z_e", "z_r", "z_chronic", "z_acute", "z_interval", "aux_loss_terms"):
        check(f"has key '{key}'", key in out)

    print("== 2. Proposition 1 (chronic ring empty at shortest horizon) ==")
    check("z_chronic[:,0] == 0 exactly", torch.count_nonzero(out["z_chronic"][:, 0, :]).item() == 0)
    check("chronic gate @ h0 ~ 0", out["stream_gate"][:, 0, 0].max().item() < 1e-3)
    check("recency radii monotone", bool((out["recency_radii"][1:] >= out["recency_radii"][:-1]).all().item()))
    print("     radii:", [round(x, 1) for x in out["recency_radii"].tolist()])

    print("== 3. bottleneck faithfulness (zero_chronic) ==")
    m.set_functional_ablation("zero_chronic")
    with torch.no_grad():
        out_zc = m(b)
    m.set_functional_ablation("full")
    delta = (out_zc["z_interval"] - out["z_interval"]).abs().sum(-1)
    check("z_interval unchanged at h0", delta[:, 0].max().item() < 1e-5)
    check("z_interval changes at long horizon", delta[:, -1].max().item() > 1e-4)

    print("== 4. gradients to radii params ==")
    mt = build(prediction_head="bce").train()
    o = mt(b)
    loss = o["logits"].pow(2).mean() + o["interval_hazard"].mean()
    loss.backward()
    check("loss finite", torch.isfinite(loss).item())
    check("core_raw grad", mt.evidence.core_raw.grad is not None)
    check("delta_raw grad", mt.evidence.delta_raw.grad is not None)
    check("log_tau grad", mt.evidence.log_tau.grad is not None)

    print("== 5. survival head monotonicity ==")
    ms = build(prediction_head="survival").eval()
    with torch.no_grad():
        os_ = ms(b)
    check("risk finite", torch.isfinite(os_["risk"]).all().item())
    check("cumulative risk monotone in horizon", bool((os_["risk"][:, 1:] >= os_["risk"][:, :-1] - 1e-5).all().item()))

    print("== 6. ablation switches ==")
    for name, kw in [
        ("wo_nesting", dict(use_nesting=False)),
        ("wo_bottleneck", dict(use_bottleneck=False)),
        ("with_historical", dict(use_historical_stream=True)),
        ("acute_only", dict(use_chronic_stream=False)),
        ("chronic_only", dict(use_acute_stream=False)),
    ]:
        mm = build(prediction_head="bce", **kw).train()
        oo = mm(b)
        (oo["logits"].pow(2).mean()).backward()
        check(f"{name}: forward+backward finite", torch.isfinite(oo["logits"]).all().item())

    print("== 7. all experiments in all 3 task configs ==")
    for task in ["stroke", "ami", "aki"]:
        config = yaml.safe_load((ROOT / f"configs/sequence_{task}_v2_1_nest_config.yaml").read_text())
        for exp in config["experiments"]:
            ec = config["experiments"][exp]
            c = dict(config)
            c["model"] = dict(ec["model"]); c["model"]["use_notes"] = False
            c["training"] = dict(ec["training"]); c["loss"] = dict(ec.get("loss", {}))
            c["rationale"] = {**config.get("rationale", {}), **ec.get("rationale", {})}
            n = len(resolve_horizon_keys(c))
            c["model"]["num_classes"] = n; c["model"]["num_horizons"] = n
            try:
                mdl = build_carer_model(c, num_icd_codes=NUM_CODES, num_lab_items=NUM_LABS,
                                        demo_input_dim=DEMO, output_dim=n).eval()
                with torch.no_grad():
                    _ = mdl(b)
                check(f"{task}/{exp}", True)
            except Exception as e:  # noqa: BLE001
                check(f"{task}/{exp} -> {type(e).__name__}: {e}", False)

    print()
    if _FAILS:
        print(f"FAILED ({len(_FAILS)}): " + "; ".join(_FAILS))
        return 1
    print("ALL NEST-SURV VALIDATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
