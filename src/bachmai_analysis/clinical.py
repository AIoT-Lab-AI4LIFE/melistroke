"""Conservative, auditable extraction of recorded clinical information.

Missing text is never negative evidence. Recorded diagnoses are distinguished
from pre-existing history, and examination scores have unverified timing.
No method here certifies a first-ever stroke, adjudicates recurrence, or infers
post-discharge survival from absence of a subsequent hospital encounter.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import re
import statistics

from .cleaning import birth_year, clean_text, code_list, folded, parse_date

CONDITIONS = {
    "hypertension": ("Hypertension", r"\btang huyet ap\b|\btha\b|\bhypertension\b", ("I10", "I11", "I12", "I13", "I15")),
    "diabetes": ("Diabetes mellitus", r"\bdai thao duong\b|\bdtd\b|\btieu duong\b|\bdiabetes\b", ("E10", "E11", "E12", "E13", "E14")),
    "dyslipidemia": ("Dyslipidemia", r"\broi loan (?:lipid|lipit|mo mau)\b|\brllp\b|\brl lipid\b|\btang (?:cholesterol|lipid|mo mau)\b", ("E78",)),
    "atrial_fibrillation": ("Atrial fibrillation", r"\brung nhi\b|\batrial fibrillation\b", ("I48",)),
    "coronary_disease": ("Coronary artery disease", r"\bbenh (?:dong mach )?vanh\b|\bbenh mach vanh\b|\bnhoi mau co tim\b|\bthieu mau (?:co )?tim\b", ("I20", "I21", "I22", "I23", "I24", "I25")),
    "heart_failure": ("Heart failure", r"\bsuy tim\b|\bheart failure\b", ("I50",)),
}
STROKE_RE = re.compile(r"\bdot quy\b|\btbmmn\b|\bnmn\b|\bnhoi mau nao\b|\b(?:xuat huyet|chay mau) nao\b|\btai bien(?: mach mau nao)?\b|\bstroke\b")
CLAUSE_RE = re.compile(r"[\n\r;]+|(?<!\d)\.(?!\d)")
NEGATION_RE = re.compile(
    r"(?:\bkhong|\bchua|\bphu nhan|\bko)\s+"
    r"(?:(?:co|tien su|bi|mac|benh|ghi nhan|phat hien|dau hieu|tung|hut|uong|su dung)\s+)*$"
)
UNCERTAIN_RE = re.compile(r"(?:\btheo doi|\bnghi|\bloai tru|\bsang loc|\bkhong ro|\bchua ro|\bkhong nho)\b[^,;\n]{0,35}$")
PRIOR_GROUPS = (
    "Prior stroke documented", "No prior stroke reported", "Unknown / timing unclear",
    "Conflicting history",
)


def no_disease_reported(text: str) -> bool:
    t = folded(text).strip(" .,:;\r\n")
    return bool(re.fullmatch(
        r"(?:tien su\s*:?\s*)?(?:khoe manh|km|"
        r"(?:hien )?chua phat hien (?:bat thuong|benh(?: ly| li)? man tinh(?: truoc day)?)|"
        r"khong (?:co )?(?:benh(?: ly| li)? man tinh|benh nen)(?: truoc day)?)", t
    ))


def mentions(text: str, pattern: str):
    """Return affirmation, negation and uncertainty at the mention level."""
    out = []
    for clause in CLAUSE_RE.split(folded(text)):
        for match in re.finditer(pattern, clause):
            left = clause[max(0, match.start() - 85):match.start()]
            if re.search(r"\b(?:gia dinh|bo|me|anh trai|chi gai)\b[^,]{0,22}$", left):
                continue
            if UNCERTAIN_RE.search(left):
                state = "Uncertain"
            elif re.search(r"\btien\s*$", left) and re.search(r"dai thao duong|\bdtd\b|diabetes", match.group()):
                state = "Uncertain"
            elif NEGATION_RE.search(left):
                state = "Absent"
            else:
                state = "Present"
            out.append({"state": state, "phrase": match.group(), "clause": clause,
                        "start": match.start(), "end": match.end()})
    return out


def history_condition(text: str, pattern: str) -> tuple[str, str]:
    mm = mentions(text, pattern)
    states = {x["state"] for x in mm}
    if {"Present", "Absent"}.issubset(states):
        return "Conflicting", "Conflicting explicit mentions"
    if "Present" in states:
        return "Present", "Personal history: affirmative mention"
    if "Absent" in states:
        return "Absent", "Personal history: explicit negative"
    if not mm and no_disease_reported(text):
        return "Absent", "Personal history: broad report of no previous disease"
    return "Unknown", "Not documented or uncertain"


def _clearly_old(clause: str, admit: datetime | None) -> bool:
    if re.search(r"\bcu\b|\bdi chung\b|\bdot quy tai phat\b|\btien su nhieu lan\b", clause):
        return True
    for n, unit in re.findall(r"\b(\d+)\s*(nam|thang|tuan)\b", clause):
        # Recent stroke mentions may describe the current episode or a transfer.
        if int(n) * {"nam": 365, "thang": 30, "tuan": 7}[unit] >= 28:
            return True
    if admit:
        for token in re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", clause):
            dt = parse_date(token)
            if dt and (admit - dt).days >= 28:
                return True
        for y in re.findall(r"\b(?:nam\s*)?((?:19|20)\d{2})\b", clause):
            if int(y) < admit.year:
                return True
    return False


def prior_stroke(history: str, process: str, admit: datetime | None):
    positive, negative, ambiguous = False, False, False
    for item in mentions(history, STROKE_RE.pattern):
        if item["state"] == "Absent":
            negative = True
        elif item["state"] == "Present":
            # Old wording or a date attached to an unrelated condition in the
            # same history line is not evidence of an old stroke.
            stroke_context = re.split(r",|\s/\s|\s-\s", item["clause"][item["start"]:])[0]
            if _clearly_old(stroke_context, admit):
                positive = True
            else:
                ambiguous = True
    for item in mentions(process, STROKE_RE.pattern):
        if item["state"] == "Present" and re.search(
            r"(?:dot quy|nhoi mau nao|xuat huyet nao).{0,24}(?:tai phat|lan\s*(?:thu\s*)?(?:[2-9]|hai|ba))", item["clause"]
        ):
            positive = True
    broad = no_disease_reported(history) and not ambiguous
    if positive and (negative or broad):
        return "Conflicting history", "Conflicting positive and negative history", False
    if positive:
        return "Prior stroke documented", "Explicit old stroke or repeated-stroke wording", False
    if negative or broad:
        return "No prior stroke reported", ("Explicit stroke-specific negative" if negative else
                                             "Broad report of no previous disease"), bool(negative)
    return "Unknown / timing unclear", ("Stroke mentioned without distinct prior-event timing" if ambiguous else
                                         "No usable stroke history"), False


def stroke_type(code: str) -> str:
    codes = code_list(code)
    prefixes = {c[:3] for c in codes}
    mapping = {"I63": "Ischemic stroke", "I61": "Intracerebral hemorrhage",
               "I60": "Subarachnoid hemorrhage", "I64": "Unspecified stroke"}
    types = {mapping[c] for c in prefixes if c in mapping}
    if len(types) > 1:
        return "Mixed stroke codes"
    if types:
        return next(iter(types))
    if any(c.startswith("G45") for c in codes):
        return "Transient ischemic attack"
    if "I69" in prefixes:
        return "Stroke sequelae"
    return "Other / missing diagnosis"


def encounter_kind(value) -> str:
    t = folded(value)
    if t == "dieu tri noi tru":
        return "Inpatient"
    if t == "dieu tri ngoai tru":
        return "Outpatient"
    if t == "dieu tri ban ngay":
        return "Day treatment"
    return "Unknown encounter type"


def disposition(end, result):
    e, r = folded(end), folded(result)
    death = "tu vong" in e or "tu vong" in r
    conflict = bool(("tu vong" in e) != ("tu vong" in r))
    if death:
        return "Recorded in-hospital death", conflict
    if "tien luong nang xin ve" in r:
        return "Requested discharge with poor prognosis", False
    if "chuyen vien" in e:
        return "Transferred to another hospital", False
    if "xin ra vien" in e:
        return "Discharge at patient request", False
    if "tron vien" in e:
        return "Left without permission", False
    if "hen kham" in e:
        return "Discharged with follow-up appointment", False
    if "cap toa" in e:
        return "Discharged with prescription", False
    if e == "ra vien":
        return "Discharged", False
    return "Other / unknown", False


def numeric(value, low, high):
    try:
        result = float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return math.nan
    return result if math.isfinite(result) and low <= result <= high else math.nan


def exam_score(texts: list[str], label: str, low: int, high: int):
    vals, invalid = set(), 0
    for text in texts:
        for clause in CLAUSE_RE.split(folded(text)):
            for m in re.finditer(rf"\b(?:{label})\s*(?:score|diem)?\s*[:=\-]?\s*(\d+(?:[.,]\d+)?)", clause):
                left = clause[max(0, m.start()-90):m.start()]
                if re.search(r"tien su|truoc dot quy|dot quy cu|nhoi mau nao cu|khi ra vien|luc ra vien", left):
                    continue
                value = float(m.group(1).replace(",", "."))
                if value.is_integer() and low <= value <= high:
                    vals.add(int(value))
                else:
                    invalid += 1
    # Never average contradictory ordinal scales or call them admission scores.
    return (next(iter(vals)) if len(vals) == 1 else math.nan), len(vals) > 1, invalid


@dataclass(frozen=True)
class LabSpec:
    label: str
    pattern: str
    unit: str
    low: float
    high: float


LABS = {
    "glucose": LabSpec("Blood glucose", r"\bglucose(?:\s*\[mau\])?(?!\s*\[dich)", "mmol/L", 1, 80),
    "creatinine": LabSpec("Creatinine", r"\bcreatinin(?:e)?(?:\s*\[mau\])?", "umol/L", 10, 3000),
    "hba1c": LabSpec("HbA1c", r"\bhba1c", "%", 3, 25),
    "ldl": LabSpec("LDL cholesterol", r"\bldl\s*-?\s*c(?:\s*\([^)]{0,140}\))?", "mmol/L", 0.1, 20),
    "hdl": LabSpec("HDL cholesterol", r"\bhdl\s*-?\s*c(?:\s*\([^)]{0,140}\))?", "mmol/L", 0.1, 8),
    "triglycerides": LabSpec("Triglycerides", r"\btriglycerid(?:es)?", "mmol/L", 0.1, 50),
    "hemoglobin": LabSpec("Hemoglobin", r"\bhgb(?:\s*\(hemoglobin\))?", "g/L", 20, 250),
    "platelets": LabSpec("Platelet count", r"\bplt(?:\s*\([^)]{0,90}\))?", "10^9/L", 5, 2000),
    "wbc": LabSpec("White blood cell count", r"\bwbc(?:\s*\([^)]{0,90}\))?", "10^9/L", 0.1, 300),
}


def extract_labs(text: str):
    """Median of distinct, explicitly unit-bearing values in the lab field.

    These are not admission values. A shortened 'mmol'/'umol' export unit is
    accepted as concentration with a flagged assumption. CSF glucose and
    hemoglobin indices are excluded. Unknown units are not guessed by magnitude.
    """
    t = folded(text).replace("μ", "u").replace("µ", "u")
    out = {}
    for name, spec in LABS.items():
        vals, rejected, unit_assumptions = [], 0, 0
        pat = spec.pattern + r"\s*(?:\(\*\)|\*)?\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(?:-\s*)?([a-z0-9^/%]+)?"
        for m in re.finditer(pat, t):
            # Avoid a bare match that subsequently steps into a CSF qualifier.
            if name == "glucose" and "dich nao tuy" in t[m.start():m.end()+30]:
                rejected += 1
                continue
            value = float(m.group(1).replace(",", "."))
            unit = (m.group(2) or "").lower()
            short = unit in {"mmol", "umol"}
            if name in {"glucose", "ldl", "hdl", "triglycerides"}:
                if unit in {"mmol/l", "mmol"}:
                    pass
                elif unit == "mg/dl":
                    value /= 18.018 if name == "glucose" else 88.57 if name == "triglycerides" else 38.67
                else:
                    rejected += 1
                    continue
            elif name == "creatinine":
                if unit in {"umol/l", "umol"}:
                    pass
                elif unit == "mg/dl":
                    value *= 88.4
                else:
                    rejected += 1
                    continue
            elif name == "hba1c":
                if unit != "%":
                    rejected += 1
                    continue
            elif name == "hemoglobin":
                if unit == "g/dl":
                    value *= 10
                elif unit != "g/l":
                    rejected += 1
                    continue
            elif unit not in {"g/l", "10^9/l", "10^3/ul", "k/ul"}:
                rejected += 1
                continue
            if not spec.low <= value <= spec.high:
                rejected += 1
                continue
            vals.append(round(value, 6))
            unit_assumptions += short
        unique = sorted(set(vals))
        out[f"lab_{name}"] = statistics.median(unique) if unique else math.nan
        out[f"lab_{name}_distinct_values"] = len(unique)
        out[f"lab_{name}_rejected_mentions"] = rejected
        out[f"lab_{name}_short_unit_assumptions"] = unit_assumptions
    return out


def treatment_documentation(text: str, pattern: str) -> str:
    states = set()
    for item in mentions(text, pattern):
        clause, start, end = item["clause"], item["start"], item["end"]
        before, around = clause[max(0, start-70):start], clause[max(0, start-70):end+35]
        if item["state"] == "Absent" or re.search(r"khong (?:co )?chi dinh|chong chi dinh|qua (?:gio|cua so)", around):
            states.add("Explicit non-treatment / contraindication")
        elif item["state"] == "Uncertain" or re.search(r"du kien|can nhac|se |hoi chan|xet chi dinh", before):
            states.add("Unclear treatment mention")
        elif re.search(r"\b(?:da|duoc|sau|tien hanh)\b", before) and not re.search(r"\btien su\b|\bcu\b", before):
            states.add("Performed-treatment wording")
        else:
            states.add("Unclear treatment mention")
    if "Performed-treatment wording" in states and "Explicit non-treatment / contraindication" in states:
        return "Conflicting treatment wording"
    for state in ("Performed-treatment wording", "Explicit non-treatment / contraindication", "Unclear treatment mention"):
        if state in states:
            return state
    return "Not documented"


def derive_encounter(record):
    r = record
    admit, discharge = parse_date(r.get("inTime")), parse_date(r.get("outTime"))
    los = (discharge-admit).total_seconds()/86400 if admit and discharge else math.nan
    negative_los = math.isfinite(los) and los < 0
    if negative_los:
        los = math.nan
    year = r.get("birth_year_resolved")
    age = admit.year - year if admit and year else math.nan
    if not 0 <= age <= 110:
        age = math.nan
    supported_age = age if r["birth_year_status"] == "Original JSON supported" else math.nan
    history = clean_text(r.get("ptPathologicalHistory"))
    process = clean_text(r.get("pathologicalProcess"))
    diagnosis = stroke_type(r.get("icdCode"))
    kind = encounter_kind(r.get("treatmentTypeName"))
    reason = folded(r.get("hospitalizationReason"))
    process_folded = folded(process)
    # A future follow-up appointment in the discharge note is never a veto.
    followup = bool(re.search(r"^(?:hen\s+)?(?:tai kham|kham lai|kham dinh ky)\b", reason)
                    or re.search(r"^(?:benh nhan\s+)?(?:di\s+)?(?:tai kham|kham lai|kham dinh ky)\b", process_folded))
    acute_imaging = bool(re.search(r"nhoi mau(?: nao)? cap|(?:xuat huyet|chay mau) nao cap", process_folded))
    focal = bool(re.search(r"liet|yeu.{0,16}(?:nua nguoi|tay|chan)|noi kho|noi ngong|that ngon|meo mieng", process_folded))
    onset = bool(re.search(r"dot ngot|khoi phat|cach (?:khi )?(?:vao|nhap) vien.{0,12}(?:gio|ngay)", process_folded))
    acute_supported = bool(acute_imaging or (onset and focal))
    prior, prior_basis, explicit_negative = prior_stroke(history, process, admit)
    end, death_conflict = disposition(r.get("treatmentEndTypeName"), r.get("treatmentResultName"))
    prefixes = {x[:3] for x in code_list(r.get("icdSubCode"))}
    row = {
        "patient_id": r["patient_id"], "encounter_id": r["encounter_id"],
        "primary_source": r["primary_source"], "batches": r["batches"],
        "source_record_count": r["source_record_count"], "exact_record_versions": r["exact_record_versions"],
        "conflict_fields": r["conflict_fields"], "material_conflict_fields": r["material_conflict_fields"],
        "quarantined": r["quarantined"], "sex": r["sex"], "sex_conflict": r["sex_conflict"],
        "birth_year_status": r["birth_year_status"], "birth_year_conflict": r["birth_year_conflict"],
        "recorded_age": age, "age_original_supported": supported_age,
        "admit_time": admit, "discharge_time": discharge,
        "admission_month": admit.strftime("%Y-%m") if admit else "Unknown",
        "discharge_month": discharge.strftime("%Y-%m") if discharge else "Unknown",
        "length_of_stay_days": los, "negative_length_of_stay": negative_los,
        "encounter_kind": kind, "stroke_type": diagnosis,
        "primary_icd": clean_text(r.get("icdCode")).upper(),
        "admission_icd_prefix": (code_list(r.get("inIcdCode")) or ["Unknown"])[0][:3],
        "discharge_icd_prefix": (code_list(r.get("icdCode")) or ["Unknown"])[0][:3],
        "followup_wording": followup, "acute_support_wording": acute_supported,
        "acute_followup_conflict": followup and acute_supported,
        "prior_stroke_group": prior, "prior_stroke_basis": prior_basis,
        "prior_stroke_explicit_negative": explicit_negative,
        "history_text_present": bool(history), "broad_negative_history": no_disease_reported(history),
        "disposition": end, "death_field_disagreement": death_conflict,
        "recorded_death": end == "Recorded in-hospital death",
        "transfer_in_documented": bool(clean_text(r.get("transferInMediOrgName"))),
        "lab_text_present": bool(clean_text(r.get("subclinicalResult"))),
        "exam_text_present": bool(clean_text(r.get("fullExam")) or clean_text(r.get("partExam"))),
        "process_text_present": bool(process),
    }
    for name, (_, pattern, icds) in CONDITIONS.items():
        state, evidence = history_condition(history, pattern)
        coded = bool(prefixes.intersection(icds))
        row[f"history_{name}"] = state
        row[f"history_{name}_basis"] = evidence
        row[f"coded_{name}"] = coded
        # Encounter diagnosis establishes documentation, not pre-stroke timing.
        row[f"documented_{name}"] = state == "Present" or coded
        # Negative pre-stroke history and a diagnosis recorded during this
        # encounter can both be true (e.g. a newly recognised condition).
        # Do not turn that difference in timing into a contradictory diagnosis.
        row[f"history_code_disagreement_{name}"] = state == "Absent" and coded
        row[f"status_{name}"] = ("Documented" if coded else "Conflicting" if state == "Conflicting"
                                 else "Documented" if row[f"documented_{name}"]
                                 else "Reported absent" if state == "Absent" else "Unknown")
        row[f"documented_{name}"] = row[f"status_{name}"] == "Documented"
    for habit, pattern in [("smoking", r"\bhut thuoc(?: la| lao)?\b|\bnghien thuoc(?: la| lao)?\b"),
                           ("alcohol", r"\buong ruou\b|\bnghien ruou\b|\bruou bia\b")]:
        mm = mentions(history, pattern)
        affirmative = [x for x in mm if x["state"] == "Present"]
        former = any(re.search(r"\b(?:da bo|bo|ngung|cai)\b.{0,25}", x["clause"][:x["end"]]) for x in affirmative)
        row[f"{habit}_documentation"] = ("Former use reported" if former else "Use reported" if affirmative
                                           else "Non-use reported" if any(x["state"] == "Absent" for x in mm)
                                           else "Unknown")
    for name, low, high in [("nihss", 0, 42), ("gcs", 3, 15), ("mrs", 0, 6)]:
        label = {"nihss": "nihss", "gcs": "gcs|glasgow", "mrs": "mrs|rankin"}[name]
        value, conflict, invalid = exam_score([r.get("fullExam") or "", r.get("partExam") or ""], label, low, high)
        row[f"exam_{name}"] = value
        row[f"exam_{name}_conflict"] = conflict
        row[f"exam_{name}_invalid_mentions"] = invalid
    summary_mrs, summary_mrs_conflict, summary_mrs_invalid = exam_score(
        [r.get("clinicalNote") or ""], "mrs|rankin", 0, 6
    )
    row["summary_mrs"] = summary_mrs
    row["summary_mrs_conflict"] = summary_mrs_conflict
    row["summary_mrs_invalid_mentions"] = summary_mrs_invalid
    bounds = {
        "systolic_bp": ("bloodPressureMax", 50, 300), "diastolic_bp": ("bloodPressureMin", 20, 200),
        "pulse": ("pulse", 20, 250), "temperature": ("temperature", 32, 43),
        "weight_kg": ("weight", 10, 300), "height_cm": ("height", 80, 230),
        "bmi_recorded": ("virBmi", 10, 70), "spo2": ("spo2", 50, 100),
    }
    invalid_vitals, zero_vitals = [], []
    row["spo2_fraction_converted"] = False
    for name, (field, low, high) in bounds.items():
        raw_value = r.get(field)
        if name == "spo2":
            fraction = numeric(raw_value, 0.000001, 1)
            if math.isfinite(fraction):
                raw_value = fraction*100
                row["spo2_fraction_converted"] = True
        value = numeric(raw_value, low, high)
        row[name] = value
        if clean_text(raw_value) and math.isnan(value):
            if numeric(raw_value, 0, 0) == 0:
                zero_vitals.append(field)
            else:
                invalid_vitals.append(field)
    bp_conflict = math.isfinite(row["systolic_bp"]) and math.isfinite(row["diastolic_bp"]) and row["diastolic_bp"] >= row["systolic_bp"]
    if bp_conflict:
        row["systolic_bp"] = row["diastolic_bp"] = math.nan
    row["bp_order_conflict"] = bp_conflict
    row["invalid_vital_fields"] = ";".join(invalid_vitals)
    row["zero_valued_vital_fields"] = ";".join(zero_vitals)
    row["height_weight_swap_candidate"] = bool(
        math.isfinite(numeric(r.get("height"), 30, 79))
        and math.isfinite(numeric(r.get("weight"), 120, 230))
    )
    calc_bmi = row["weight_kg"]/(row["height_cm"]/100)**2 if math.isfinite(row["weight_kg"]) and math.isfinite(row["height_cm"]) else math.nan
    row["bmi_calculated"] = calc_bmi if 10 <= calc_bmi <= 70 else math.nan
    row["bmi_disagreement"] = math.isfinite(row["bmi_calculated"]) and math.isfinite(row["bmi_recorded"]) and abs(row["bmi_calculated"]-row["bmi_recorded"]) > 1
    row["bmi"] = row["bmi_calculated"] if math.isfinite(row["bmi_calculated"]) else row["bmi_recorded"]
    row.update(extract_labs(clean_text(r.get("subclinicalResult"))))
    for modality, pattern in [("ct", r"\b(?:clvt|ct|cat lop vi tinh)\b"), ("mri", r"\b(?:mri|cong huong tu)\b")]:
        text = clean_text(r.get("subclinicalResult"))
        row[f"{modality}_report_mentioned"] = any(x["state"] == "Present" for x in mentions(text, pattern))
    treatment = clean_text(r.get("clinicalNote"))
    row["ivt_documentation"] = treatment_documentation(treatment, r"\btieu soi huyet\b|\balteplase\b|\bactilyse\b")
    row["evt_documentation"] = treatment_documentation(treatment, r"\blay huyet khoi\b|\blay huyet tac\b|\bthrombectomy\b")
    row["documented_condition_count"] = sum(row[f"documented_{n}"] for n in CONDITIONS)
    row["condition_information_count"] = sum(row[f"status_{n}"] != "Unknown" for n in CONDITIONS)
    row["verified_age_group"] = ("18-49" if 18 <= supported_age < 50 else "50-64" if 50 <= supported_age < 65
                                  else "65-79" if 65 <= supported_age < 80 else "80+" if 80 <= supported_age <= 110
                                  else "Under 18" if 0 <= supported_age < 18 else "Age unverified")
    return row
