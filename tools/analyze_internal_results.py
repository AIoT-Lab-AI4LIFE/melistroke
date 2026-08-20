#!/usr/bin/env python
"""Pool and compare HACED runs on the internal benchmark.

run_haced.py writes final_summary.json as a mean over folds. With ~50 positives
at seven days that average is unstable, and pooling the raw fold probabilities
is worse: each fold is a separately fitted model, so its scores live on their own
scale and concatenating them destroys the ranking. Everything here rank-normalises
inside each fold first, which reproduces the per-fold mean while giving one
pooled curve to bootstrap.

    python tools/analyze_internal_results.py \
        --runs results/haced/internal/HACED results/haced/internal/HACED_tuned \
        --dataset data/internal_recurrent_v1
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HORIZONS = ["stroke_7d", "stroke_30d", "stroke_90d"]
ALL_HORIZONS = HORIZONS + ["stroke_180d", "stroke_365d"]

# L_gate's hard-coded table (model.py::_gate_prior_loss) after the historical
# stream is masked out and the row renormalised. Chronic share only.
GATE_PRIOR = {"stroke_7d": 0.222, "stroke_30d": 0.278, "stroke_90d": 0.471,
              "stroke_180d": 0.647, "stroke_365d": 0.765}

# MIMIC-IV exp21_haced_rank_no_historical, same architecture, fixed split.
MIMIC = {"stroke_7d": (0.7603, 0.1144, 0.0239), "stroke_30d": (0.7599, 0.1368, 0.0298),
         "stroke_90d": (0.7579, 0.1571, 0.0386)}


def load_run(run_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(run_dir / "predictions" / "preds_fold_*.csv")))
    if not files:
        raise SystemExit(f"no predictions under {run_dir}")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["fold"] = int(Path(f).stem.split("_")[-1])
        frames.append(d)
    P = pd.concat(frames, ignore_index=True)
    if P.sample_id.duplicated().any():
        raise SystemExit(f"{run_dir}: folds overlap, pooling would double-count")
    return P


def ranked(P: pd.DataFrame, horizon: str) -> pd.DataFrame:
    Q = P[P[f"mask_{horizon}_x"] == 1].copy()
    Q["r"] = Q.groupby("fold")[f"prob_{horizon}"].rank(pct=True)
    Q["y"] = Q[f"y_true_{horizon}"]
    return Q


def bootstrap(y, s, groups, n_boot, seed=0):
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    index_by_group = {g: np.where(groups == g)[0] for g in uniq}
    aucs, aps = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([index_by_group[g] for g in pick])
        yy, ss = y[idx], s[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        aucs.append(roc_auc_score(yy, ss))
        aps.append(average_precision_score(yy, ss))
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return q(aucs), q(aps), float(np.mean(np.asarray(aucs) > 0.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dataset", default="data/internal_recurrent_v1")
    ap.add_argument("--baseline", default=None,
                    help="baseline_metrics.csv from tools/baseline_internal.py")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--paired", action="store_true",
                    help="paired bootstrap of the difference between every pair of runs; the only "
                         "valid way to rank runs that scored the same samples on the same folds")
    ap.add_argument("--average", nargs="+", default=None,
                    help="treat these runs as seeds of one model: average their within-fold ranks "
                         "and report the ensemble alongside the individual runs")
    args = ap.parse_args()

    meta = {}
    with (Path(args.dataset) / "patients_multihorizon.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                s = json.loads(line)
                meta[s["sample_id"]] = (s["is_last_visit"], s["history_length"])

    summary = []
    for run in args.runs:
        run_dir = Path(run)
        P = load_run(run_dir)
        P["is_last"] = P.sample_id.map(lambda x: meta[x][0])
        P["hl"] = P.sample_id.map(lambda x: meta[x][1])
        name = run_dir.name

        print("\n" + "=" * 104)
        print(f"RUN: {name}   ({len(P)} sample gộp out-of-fold)")
        print("=" * 104)

        print(f"{'horizon':<13}{'n':>6}{'pos':>5}{'prev':>8}   {'AUROC [95% CI]':<25}"
              f"{'AUPRC [95% CI]':<25}{'lift':>6}{'P>0.5':>8}   {'MIMIC AUROC':>12}")
        for h in HORIZONS:
            Q = ranked(P, h)
            y, s, g = Q.y.values, Q.r.values, Q.patient_id.values
            auc, apr, prev = roc_auc_score(y, s), average_precision_score(y, s), y.mean()
            (lo, hi), (alo, ahi), pgt = bootstrap(y, s, g, args.n_boot)
            print(f"{h:<13}{len(y):>6}{int(y.sum()):>5}{prev*100:>7.2f}%   "
                  f"{auc:.3f} [{lo:.3f}, {hi:.3f}]      {apr:.3f} [{alo:.3f}, {ahi:.3f}]     "
                  f"{apr/prev:>4.1f}x{pgt*100:>7.1f}%   {MIMIC[h][0]:>12.3f}")
            summary.append({"run": name, "horizon": h, "AUROC": auc, "AUPRC": apr,
                            "prevalence": prev, "lift": apr / prev,
                            "AUROC_lo": lo, "AUROC_hi": hi})

        print("\n  phân tầng (AUROC):")
        print(f"  {'horizon':<13}{'toàn bộ':>10}{'T=1':>10}{'T>=2':>10}{'không phải lượt cuối':>24}")
        for h in HORIZONS:
            Q = ranked(P, h)
            cells = []
            for sel in [Q.index == Q.index, Q.hl == 1, Q.hl >= 2, ~Q.is_last]:
                S = Q[sel]
                cells.append(f"{roc_auc_score(S.y, S.r):.3f}" if S.y.sum() >= 3 else "  n/a")
            print(f"  {h:<13}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>24}")

        print("\n  gate (tỷ trọng chronic) vs prior của L_gate:")
        print(f"  {'horizon':<13}{'prior':>8}{'quan sát':>10}{'lệch':>8}{'std giữa sample':>18}")
        for h in ALL_HORIZONS:
            col = f"gate_chronic_{h}"
            if col not in P:
                continue
            obs, sd = P[col].mean(), P[col].std()
            print(f"  {h:<13}{GATE_PRIOR[h]:>8.3f}{obs:>10.3f}{obs-GATE_PRIOR[h]:>+8.3f}{sd:>18.4f}")

        for h in HORIZONS:
            Q = ranked(P, h)
            raw = Q[f"prob_{h}"]
            if raw.max() < 0.5:
                print(f"\n  ! {h}: xác suất cao nhất chỉ {raw.max():.3f} -> F1/Precision/Recall ở "
                      "ngưỡng 0.5 sẽ bằng 0; dùng Recall@FPR thay thế.")
                break

    if args.paired and len(args.runs) > 1:
        print("\n" + "=" * 104)
        print("BOOTSTRAP GHÉP CẶP — hiệu giữa hai run trên CÙNG sample")
        print("CI chứa 0 nghĩa là không phân biệt được; chọn 'bản thắng' khi đó là khớp nhiễu.")
        print("=" * 104)
        loaded = {Path(r).name: load_run(Path(r)) for r in args.runs}
        common = sorted(set.intersection(*[set(v.sample_id) for v in loaded.values()]))
        loaded = {k: v.set_index("sample_id").loc[common] for k, v in loaded.items()}
        names = list(loaded)
        rng = np.random.RandomState(11)
        for h in HORIZONS:
            ref = loaded[names[0]]
            keep = ref[f"mask_{h}_x"].values == 1
            y = ref.loc[keep, f"y_true_{h}"].values
            g = ref.loc[keep, "patient_id"].values
            rk = {}
            for n_ in names:
                Q = loaded[n_][keep].copy()
                rk[n_] = Q.groupby("fold")[f"prob_{h}"].rank(pct=True).values
            uniq = np.unique(g)
            idx_by_group = {x: np.where(g == x)[0] for x in uniq}
            print(f"\n--- {h}  (n={int(keep.sum())}, pos={int(y.sum())})")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    d_auc = roc_auc_score(y, rk[a]) - roc_auc_score(y, rk[b])
                    d_ap = average_precision_score(y, rk[a]) - average_precision_score(y, rk[b])
                    da, dp = [], []
                    for _ in range(args.n_boot):
                        pick = rng.choice(uniq, len(uniq), replace=True)
                        ii = np.concatenate([idx_by_group[x] for x in pick])
                        yy = y[ii]
                        if yy.sum() == 0 or yy.sum() == len(yy):
                            continue
                        da.append(roc_auc_score(yy, rk[a][ii]) - roc_auc_score(yy, rk[b][ii]))
                        dp.append(average_precision_score(yy, rk[a][ii])
                                  - average_precision_score(yy, rk[b][ii]))
                    la, ha = np.percentile(da, 2.5), np.percentile(da, 97.5)
                    lp, hp = np.percentile(dp, 2.5), np.percentile(dp, 97.5)
                    verdict = lambda lo, hi: "KHÁC BIỆT" if lo * hi > 0 else "không phân biệt được"
                    print(f"    {a:<15}- {b:<15} ΔAUROC {d_auc:+.3f} [{la:+.3f},{ha:+.3f}] "
                          f"{verdict(la, ha):<22} ΔAUPRC {d_ap:+.4f} [{lp:+.4f},{hp:+.4f}] "
                          f"{verdict(lp, hp)}")

    if args.average:
        print("\n" + "=" * 104)
        print(f"TRUNG BÌNH HẠT GIỐNG — {len(args.average)} run gộp bằng trung bình thứ hạng trong fold")
        print("=" * 104)
        seeds = {Path(r).name: load_run(Path(r)).set_index("sample_id") for r in args.average}
        common = sorted(set.intersection(*[set(v.index) for v in seeds.values()]))
        seeds = {k: v.loc[common] for k, v in seeds.items()}
        first = next(iter(seeds.values()))
        print(f"{'horizon':<13}" + "".join(f"{n_:>16}" for n_ in seeds) + f"{'TB hạt giống':>16}{'độ lệch':>10}")
        for h in HORIZONS:
            keep = first[f"mask_{h}_x"].values == 1
            y = first.loc[keep, f"y_true_{h}"].values
            per, ranks = [], []
            for n_, Q in seeds.items():
                r = Q[keep].groupby("fold")[f"prob_{h}"].rank(pct=True).values
                ranks.append(r)
                per.append(roc_auc_score(y, r))
            ens = roc_auc_score(y, np.mean(ranks, axis=0))
            print(f"{h:<13}" + "".join(f"{v:>16.3f}" for v in per)
                  + f"{ens:>16.3f}{np.std(per):>10.3f}")
        print("\ncột 'độ lệch' là SÀN NHIỄU: mọi chênh lệch giữa các cấu hình nhỏ hơn nó đều vô nghĩa.")

    if len(args.runs) > 1:
        print("\n" + "=" * 104)
        print("SO SÁNH CÁC RUN")
        print("=" * 104)
        S = pd.DataFrame(summary)
        for metric in ("AUROC", "AUPRC"):
            piv = S.pivot(index="horizon", columns="run", values=metric).reindex(HORIZONS)
            print(f"\n{metric}:")
            print(piv.round(4).to_string())

    if args.baseline and Path(args.baseline).exists():
        B = pd.read_csv(args.baseline)
        print("\n" + "=" * 104)
        print("SÀN THAM CHIẾU — baseline đặc trưng tay (cùng fold)")
        print("=" * 104)
        S = pd.DataFrame(summary)
        for metric in ("AUROC", "AUPRC"):
            rows = []
            for h in HORIZONS:
                row = {"horizon": h}
                for m in B.model.unique():
                    v = B[(B.model == m) & (B.horizon == h)][metric]
                    if len(v):
                        row[m] = float(v.iloc[0])
                for r in S.run.unique():
                    v = S[(S.run == r) & (S.horizon == h)][metric]
                    if len(v):
                        row[r] = float(v.iloc[0])
                rows.append(row)
            print(f"\n{metric}:")
            print(pd.DataFrame(rows).set_index("horizon").round(4).to_string())
        print("\nHACED chỉ thực sự thắng khi vượt CẢ AUROC lẫn AUPRC của baseline tốt nhất.")


if __name__ == "__main__":
    main()
