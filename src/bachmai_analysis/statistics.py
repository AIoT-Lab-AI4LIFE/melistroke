"""Denominator-aware descriptive tables and prespecified exploratory contrasts."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy import stats

from .clinical import CONDITIONS, LABS


def wilson(successes: int, total: int, alpha=0.05):
    if total == 0:
        return math.nan, math.nan
    z = stats.norm.ppf(1-alpha/2)
    p = successes/total
    center = (p+z*z/(2*total))/(1+z*z/total)
    half = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return (0. if successes == 0 else max(0., center-half),
            1. if successes == total else min(1., center+half))


def difference_ci(n1, total1, n0, total0):
    """Newcombe independent-proportions interval from Wilson intervals."""
    if min(total1, total0) == 0:
        return math.nan, math.nan, math.nan
    p1, p0 = n1/total1, n0/total0
    l1, u1 = wilson(n1, total1)
    l0, u0 = wilson(n0, total0)
    d = p1-p0
    return d, d-math.sqrt((p1-l1)**2+(u0-p0)**2), d+math.sqrt((u1-p1)**2+(p0-l0)**2)


def fdr_bh(values):
    """Benjamini-Hochberg adjustment, excluding undefined tests."""
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    valid = np.flatnonzero(np.isfinite(arr))
    order = valid[np.argsort(arr[valid], kind="stable")]
    if len(order):
        adjusted = arr[order]*len(order)/np.arange(1, len(order)+1)
        out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


@dataclass(frozen=True)
class Measure:
    key: str
    label: str
    kind: str
    value: object = True
    knowledge: str | None = None


BASELINE = [
    Measure("age_original_supported", "Age, original JSON supported (years)", "continuous"),
    Measure("sex", "Female sex", "category", "Female", "sex"),
    Measure("bmi", "Recorded/calculated BMI (kg/m2)", "continuous"),
    *[Measure(f"status_{k}", f"{v[0]} documented", "documentation", "Documented") for k,v in CONDITIONS.items()],
    Measure("smoking_documentation", "Smoking use reported (current/unspecified)", "documentation", "Use reported"),
    Measure("smoking_documentation", "Former smoking reported", "documentation", "Former use reported"),
    Measure("alcohol_documentation", "Alcohol use reported (current/unspecified)", "documentation", "Use reported"),
    Measure("history_text_present", "Personal history field populated", "binary"),
    Measure("transfer_in_documented", "Referring hospital documented", "binary"),
]
CLINICAL = [
    *[Measure("stroke_type", value, "category", value) for value in ["Ischemic stroke", "Intracerebral hemorrhage", "Subarachnoid hemorrhage", "Unspecified stroke"]],
    Measure("exam_nihss", "Examination NIHSS, timing unverified", "continuous"),
    Measure("exam_gcs", "Examination GCS, timing unverified", "continuous"),
    Measure("exam_mrs", "Examination mRS, timing unverified", "continuous"),
    Measure("summary_mrs", "Summary-note mRS, timing unverified", "continuous"),
    Measure("systolic_bp", "Recorded systolic BP (mmHg)", "continuous"),
    Measure("diastolic_bp", "Recorded diastolic BP (mmHg)", "continuous"),
    Measure("pulse", "Recorded pulse (beats/min)", "continuous"),
    Measure("temperature", "Recorded temperature (degrees C)", "continuous"),
    Measure("spo2", "Recorded oxygen saturation (%)", "continuous"),
    Measure("ct_report_mentioned", "CT wording in investigation field", "binary"),
    Measure("mri_report_mentioned", "MRI wording in investigation field", "binary"),
    *[Measure(f"lab_{k}", f"{v.label} ({v.unit}), reported-value median", "continuous") for k,v in LABS.items()],
    Measure("ivt_documentation", "IVT performed-treatment wording", "documentation", "Performed-treatment wording"),
    Measure("evt_documentation", "EVT performed-treatment wording", "documentation", "Performed-treatment wording"),
]
DISPOSITIONS = [
    "Discharged", "Discharged with follow-up appointment", "Discharged with prescription",
    "Transferred to another hospital", "Discharge at patient request",
    "Requested discharge with poor prognosis", "Recorded in-hospital death",
    "Left without permission", "Other / unknown",
]
OUTCOMES = [
    Measure("length_of_stay_days", "Length of stay (days)", "continuous"),
    *[Measure("disposition", value, "category", value) for value in DISPOSITIONS],
    Measure("death_field_disagreement", "Discordant death fields", "binary"),
]


def summarize(frame: pd.DataFrame, measure: Measure):
    n = len(frame)
    series = frame[measure.key] if measure.key in frame else pd.Series(dtype=float)
    result = {"variable": measure.key, "label": measure.label, "kind": measure.kind,
              "group_n": n, "positive_n": math.nan, "available_n": 0,
              "unknown_n": n, "denominator_n": 0, "percent": math.nan,
              "ci_low": math.nan, "ci_high": math.nan, "median": math.nan,
              "q1": math.nan, "q3": math.nan, "mean": math.nan, "sd": math.nan}
    if measure.kind == "continuous":
        v = pd.to_numeric(series, errors="coerce").dropna().astype(float)
        result.update(available_n=len(v), unknown_n=n-len(v), denominator_n=len(v))
        if len(v):
            q = v.quantile([.25, .5, .75])
            result.update(median=q.loc[.5], q1=q.loc[.25], q3=q.loc[.75], mean=v.mean(),
                          sd=v.std(ddof=1) if len(v)>1 else math.nan,
                          display=f"{q.loc[.5]:.1f} [{q.loc[.25]:.1f}, {q.loc[.75]:.1f}]")
        else:
            result["display"] = "Not available"
    else:
        positive = int((series == measure.value).sum())
        unknown = int(series.isna().sum())
        if measure.kind == "documentation":
            unknown = int(series.isna().sum() + series.isin(["Unknown", "Conflicting", "Not documented", "Unclear treatment mention", "Conflicting treatment wording"]).sum())
        if measure.knowledge == "sex":
            unknown = int((~series.isin(["Male", "Female"])).sum())
        # Documentation rates use all patients; female sex uses known sex only.
        denominator = n-unknown if measure.knowledge == "sex" else n
        lo, hi = wilson(positive, denominator)
        percentage = positive/denominator*100 if denominator else math.nan
        result.update(positive_n=positive, available_n=n-unknown, unknown_n=unknown,
                      denominator_n=denominator, percent=percentage, ci_low=lo*100, ci_high=hi*100,
                      display=f"{positive:,}/{denominator:,} ({percentage:.1f}%)" if denominator else "Not available")
    return result


def descriptive_table(frame, measures, group_column=None, groups=None):
    selections = [("All patients", frame)]
    if group_column:
        for group in groups if groups is not None else sorted(frame[group_column].dropna().unique()):
            subset = frame.loc[frame[group_column] == group]
            if len(subset):
                selections.append((group, subset))
    rows = []
    for name, sub in selections:
        for measure in measures:
            row = summarize(sub, measure)
            row["group"] = name
            rows.append(row)
    long = pd.DataFrame(rows)
    if not len(long):
        return long, pd.DataFrame()
    order = [x.label for x in measures]
    wide = long.pivot(index="label", columns="group", values="display").reindex(order)
    columns = [name for name, _ in selections]
    wide = wide.reindex(columns=columns)
    wide.columns = [f"{name} (N={len(sub):,})" for name, sub in selections]
    missing = long.loc[long.group == "All patients"].set_index("label")["unknown_n"]
    wide["Unknown n (all)"] = missing.reindex(order).astype(int).values
    wide.index.name = "Characteristic"
    return long, wide.reset_index()


def categorical_test(n1, total1, n0, total0):
    if min(total1,total0) == 0:
        return math.nan, "Not tested: empty group"
    tab = np.array([[n1, total1-n1], [n0,total0-n0]])
    if np.any(tab.sum(axis=0) == 0):
        return 1., "Constant outcome"
    expected = stats.contingency.expected_freq(tab)
    if np.any(expected < 5):
        return float(stats.fisher_exact(tab).pvalue), "Fisher exact"
    return float(stats.chi2_contingency(tab, correction=False).pvalue), "Pearson chi-square"


def comparisons(frame, seed=20261019, bootstrap=1000):
    """Prespecified descriptive contrasts; no adjustment for confounding.

    The condition family tests documentation rates over all patients. A separate
    sensitivity uses explicit condition-specific negative history (broad healthy
    statements excluded). FDR is applied within contrast and family.
    """
    rng = np.random.default_rng(seed)
    rows = []
    selections = [
        ("Sex", "sex", "Female", "Male"),
        ("Stroke-code category", "stroke_type", "Intracerebral hemorrhage", "Ischemic stroke"),
        ("Stroke-specific history sensitivity", "prior_stroke_group", "Prior stroke documented", "No prior stroke reported"),
    ]
    for contrast, key, g1, g0 in selections:
        a, b = frame.loc[frame[key] == g1], frame.loc[frame[key] == g0]
        if contrast == "Stroke-specific history sensitivity":
            # Broad "previously healthy" statements select for absence of the
            # very comorbidities being compared. They must not be controls in
            # a risk-factor contrast. Sparse stroke-specific negatives also
            # do not support inferential comparisons.
            b = b.loc[b.prior_stroke_explicit_negative]
        for name, (label, _, _) in CONDITIONS.items():
            for sensitivity in [False, True]:
                x, y = a, b
                if sensitivity:
                    def known(sub):
                        specific_negative = sub[f"history_{name}_basis"] == "Personal history: explicit negative"
                        return sub.loc[(sub[f"history_{name}"] == "Present") | specific_negative]
                    x, y = known(x), known(y)
                    n1, n0 = int((x[f"history_{name}"] == "Present").sum()), int((y[f"history_{name}"] == "Present").sum())
                else:
                    n1, n0 = int(x[f"documented_{name}"].sum()), int(y[f"documented_{name}"].sum())
                d, lo, hi = difference_ci(n1, len(x), n0, len(y))
                p, test = categorical_test(n1, len(x), n0, len(y))
                if min(len(x),len(y)) < 20:
                    d = lo = hi = p = math.nan
                    test = "Not tested: fewer than 20 assessable patients in a group"
                rows.append({"contrast": contrast, "group_1": g1, "group_0": g0,
                             "variable": name, "label": label,
                             "family": "Explicit-history sensitivity" if sensitivity else "Condition documentation",
                             "effect_type": "Percentage-point difference", "n_1": len(x), "n_0": len(y),
                             "positive_1": n1, "positive_0": n0, "effect": d*100,
                             "ci_low": lo*100, "ci_high": hi*100, "p_value": p, "test": test,
                             "interpretation": "Unadjusted exploratory association; documentation and selection may differ"})
        for variable, label, normal in [
            ("age_original_supported", "Age, original JSON supported", True),
            ("exam_nihss", "Recorded examination NIHSS", False),
            ("length_of_stay_days", "Length of stay", False),
        ]:
            x = a[variable].dropna().to_numpy(dtype=float)
            y = b[variable].dropna().to_numpy(dtype=float)
            d = lo = hi = p = math.nan
            test = "Not tested: insufficient observations"
            required_n = 20 if contrast == "Stroke-specific history sensitivity" else 2
            if min(len(x),len(y)) >= required_n:
                if normal:
                    d = float(x.mean()-y.mean())
                    vx, vy = x.var(ddof=1)/len(x), y.var(ddof=1)/len(y)
                    se = math.sqrt(vx+vy)
                    if se:
                        dof = (vx+vy)**2/(vx*vx/(len(x)-1)+vy*vy/(len(y)-1))
                        delta = stats.t.ppf(.975,dof)*se
                        lo, hi = d-delta, d+delta
                        p = float(stats.ttest_ind(x,y,equal_var=False).pvalue)
                    else:
                        lo = hi = d
                        p = 1. if d == 0 else 0.
                    test = "Welch t-test"
                else:
                    d = float(np.median(x)-np.median(y))
                    boot = np.array([np.median(rng.choice(x,len(x),replace=True))-np.median(rng.choice(y,len(y),replace=True)) for _ in range(bootstrap)])
                    lo, hi = np.quantile(boot,[.025,.975])
                    p = float(stats.mannwhitneyu(x,y,alternative="two-sided",method="asymptotic").pvalue)
                    test = "Mann-Whitney U; bootstrap median-difference CI"
            rows.append({"contrast": contrast, "group_1": g1,"group_0": g0,"variable": variable,
                         "label": label,"family": "Continuous measures","effect_type": "Mean difference" if normal else "Median difference",
                         "n_1":len(x),"n_0":len(y),"positive_1":math.nan,"positive_0":math.nan,
                         "effect":d,"ci_low":lo,"ci_high":hi,"p_value":p,"test":test,
                         "interpretation":"Mann-Whitney tests distributions, not necessarily medians; timing and missingness limit interpretation" if not normal else "Original-supported subset; unadjusted comparison"})
    result = pd.DataFrame(rows)
    result["q_value_bh"] = np.nan
    for _, idx in result.groupby(["contrast","family"]).groups.items():
        result.loc[idx,"q_value_bh"] = fdr_bh(result.loc[idx,"p_value"])
    return result
