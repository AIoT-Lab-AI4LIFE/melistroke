"""Clinical stroke-risk formulas, ported from `risk_calculators/` on `main`.

base_calculator, cha2ds2_vasc, framingham, brain_care, factory, metrics and
feature_extractor are byte-identical copies. The formulas, point tables and
thresholds are untouched, so a score here is the score the clinician's
calculator produces.

internal_adapter is the only new file. The internal cohort stores its data
differently from MIMIC-IV, and the adapter reshapes it into the schema
feature_extractor already expects instead of editing the extractor.
"""
