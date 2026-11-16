"""High-specificity chart rules with evidence and explicit unknown states.

These are recorded-data abstractions, not physician adjudication. No absence is
inferred from silence, no fixed time gap defines recurrence, and no score/date
is invented to fill a missing field.
"""
from __future__ import annotations

from datetime import datetime
import math
import re

from ..cleaning import clean_text, code_list, folded, parse_date
from ..clinical import CONDITIONS, LABS, derive_encounter, stroke_type
from .sources import segments

GROUPS = ["First-ever (explicit documentation)", "Recurrent (rule-supported)", "Undetermined"]
INFARCT=r"nhoi mau(?!\s+(?:co tim|tim\b|ruot\b|than\b(?!\s+(?:nao|nen))|phoi\b|lach\b|mac treo|chi\b))(?: nao)?"
STROKE = re.compile(rf"\bdot quy(?: nao)?\b|\b{INFARCT}\b|\bnmn\b|\btbmmn\b|\btai bien mach mau nao\b|\b(?:xuat huyet|chay mau) (?:nao|duoi nhen)\b|\bstroke\b")
OLD = re.compile(r"\bcu\b|\bdi chung\b|\btruoc day\b|\bda tung\b|\bdot truoc\b|\blan truoc\b")
FAMILY = re.compile(r"\b(?:gia dinh|bo|me|cha|anh trai|chi gai|em trai|em gai)\b")
PREVENTION = re.compile(r"du phong|phong ngua|nguy co|de phong|tranh|tu van|sang loc")
RECURRENT = re.compile(rf"(?:dot quy(?: nao)?|{INFARCT}|xuat huyet nao|tbmmn|nmn)[^,;:.]{{0,28}}(?:tai phat|lan\s*(?:thu\s*)?(?:[2-9]|hai|ba))")
FIRST = re.compile(rf"(?:dot quy(?: nao)?|{INFARCT}|xuat huyet nao|tbmmn)[^,;:.]{{0,20}}(?:lan (?:dau|thu nhat)|dau tien)")
FOCAL = re.compile(r"\bliet\b|\bye[u]? (?:nua nguoi|1/2|tay|chan)\b|\bnoi kho\b|\bnoi ngong\b|\bthat ngon\b|\bmeo mieng\b|\bmat thi luc\b|\bhon me\b|\broi loan y thuc\b|\blo mo\b")
ONSET = re.compile(r"dot ngot|khoi phat|tu nhien|(?:sang|hom) nay|(?:cach|truoc).{0,25}(?:vao|nhap) vien|\b\d+\s*(?:gio|ngay) (?:nay|truoc)\b|(?:khoang|luc).{0,45}xuat hien")
ACUTE = re.compile(rf"(?:{INFARCT}|xuat huyet nao|chay mau nao|xuat huyet duoi nhen|dot quy(?: nao)?)[^,;:.]{{0,45}}\b(?:cap(?!\s+cuu)|moi)\b|\b(?:o|ton thuong) (?:{INFARCT}|xuat huyet nao)[^,;:.]{{0,30}}\bmoi\b")
FOLLOWUP = re.compile(r"^(?:benh nhan\s+|nguoi benh\s+|di\s+)?(?:hen\s+)?(?:tai kham|kham lai|kham dinh ky|cap thuoc|lay thuoc)\b")
PATTERNS = {k: re.compile(v[1]) for k, v in CONDITIONS.items()}
SYMPTOMS = {
    "weakness": ("Motor weakness / paresis documented", re.compile(r"\bliet\b|\byeu (?:nua nguoi|1/2|tay|chan)\b")),
    "speech": ("Speech / language impairment documented", re.compile(r"noi kho|noi ngong|that ngon")),
    "dysphagia": ("Dysphagia documented", re.compile(r"nuot kho|roi loan nuot|sac khi (?:an|uong)")),
    "consciousness": ("Impaired consciousness documented", re.compile(r"hon me|lo mo|roi loan y thuc|y thuc cham")),
}
CARE = {
    "ivt": ("IV thrombolysis", re.compile(r"tieu soi huyet|alteplase|actilyse|tenecteplase")),
    "evt": ("Mechanical thrombectomy", re.compile(r"lay huyet khoi|lay huyet tac|thrombectomy")),
    "rehabilitation": ("Rehabilitation care", re.compile(r"phuc hoi chuc nang|\bphcn\b|tap van dong|vat ly tri lieu")),
    "antiplatelet": ("Antiplatelet therapy", re.compile(r"chong ket tap tieu cau|aspirin|clopidogrel|duoplavin")),
    "anticoagulant": ("Anticoagulant therapy", re.compile(r"chong dong|rivaroxaban|apixaban|dabigatran|warfarin|sintrom")),
    "statin": ("Statin therapy", re.compile(r"\bstatin\b|atorvastatin|rosuvastatin|simvastatin")),
}
EXTRA_DOMAINS={
    "depression":("Depression diagnosis documented (not a CES-D score)",re.compile(r"\btram cam\b|\bdepression\b")),
    "anxiety":("Anxiety disorder documented (not a survey score)",re.compile(r"roi loan lo au|\banxiety\b")),
    "fatigue":("Fatigue symptom wording (not an MFIS score)",re.compile(r"\bmet moi\b|\bfatigue\b")),
}


def assertion(text, match):
    """Mention-level polarity; broad healthy statements are never negatives."""
    left = text[max(0, match.start()-100):match.start()]
    if re.search(r"(?:trung tam|\btt|khoa|don vi|benh vien)\s*$",left):return "Institution"
    # A family actor is not the patient; "theo lời người nhà" is not an actor.
    local = re.split(r"[,;]|=>|\bnhung\b|\btuy nhien\b", left)[-1]
    family_actor=re.search(r"\b(?:gia dinh|bo|me|cha|anh trai|chi gai|em trai|em gai)\s*(?:\d+\s*tuoi\s*)?(?:(?:bi|mac|tung|co|benh|tien su|da|duoc chan doan)\s*)*$",local)
    if family_actor and not re.search(r"tien su ca nhan|ban than|benh nhan", local):
        return "Family"
    if re.search(r"\btien\s*$", left) and re.search(r"dai thao duong|\bdtd\b", match.group()):
        return "Uncertain"
    if re.search(r"(?:khong ro|chua ro|chua khai thac|khong khai thac|khong xac dinh|chua xac dinh|khong nho).{0,30}$", local):
        return "Uncertain"
    if re.search(r"(?:khong|chua|phu nhan|ko)\s+(?:(?:co|bi|mac|tung|tien su|ghi nhan|phat hien|chan doan|dau hieu|benh|la|truoc day)\s+)*$", local):
        return "Absent"
    if re.search(r"(?:theo doi|nghi|nghi ngo|loai tru|co the|sang loc)\b.{0,25}$", local):
        return "Uncertain"
    if PREVENTION.search(local[-50:]):return "Uncertain"
    return "Present"


def states(items):
    values = {x for x in items if x in ("Present", "Absent")}
    return "Conflicting" if len(values) == 2 else "Documented" if "Present" in values else "Reported absent" if "Absent" in values else "Unknown"


def personal(segment):
    return segment["section"] != "family" and segment["field"] != "ptPathologicalHistoryFamily"


def old_context(t, m, segment, admit=None):
    # Do not borrow "old" from a different diagnosis later in the same line.
    fragment = re.split(r",|\s/\s", t[m.start():])[0][:130]
    history = segment["section"] in ("history", "history_field")
    immediate=fragment[:55]
    if re.search(r"\bcap\b|\bmoi\b", immediate) and not re.search(r"(?:nao|nmn|tbmmn)\s+cu",immediate): return False
    if OLD.search(immediate): return True
    if segment["section"] == "history" or re.search(r"tien su\s*:?\s*$", t[max(0,m.start()-25):m.start()]):
        return True
    if history and re.search(r"cach\s+\d+\s+nam",fragment):return True
    if history and admit and any(int(y)<admit.year for y in re.findall(r"\b(?:19|20)\d{2}\b",fragment)):return True
    return False


def dated_reference(t, m):
    """Dates attached to this stroke mention, preserving stated precision."""
    fragment = re.split(r",|\s/\s", t[m.end():])[0][:100]
    # Stop before a new clinical concept; its date belongs to that disease.
    fragment = re.split(r"tang huyet ap|dai thao duong|phau thuat|mo u|benh mach vanh", fragment)[0]
    dates = []
    for match in re.finditer(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b", fragment):
        try: dates.append((datetime(int(match[3]), int(match[2]), int(match[1])).strftime("%Y-%m-%d"), "day"))
        except ValueError: pass
    if dates: return dates[-1]
    for match in re.finditer(r"(?:thang\s*)?\b(\d{1,2})/((?:19|20)\d{2})\b", fragment):
        if 1 <= int(match[1]) <= 12: dates.append((f"{int(match[2]):04d}-{int(match[1]):02d}", "month"))
    if dates: return dates[-1]
    years = re.findall(r"\b(?:19|20)\d{2}\b", fragment)
    return (years[-1], "year") if years else (None, "unknown")


def extract(record, *, evidence_segments=None):
    row = derive_encounter(record)  # reuse range/unit checks, NOT legacy history labels
    if row["negative_length_of_stay"]:row["discharge_time"]=None
    legacy={"prior_stroke_group","prior_stroke_basis","prior_stroke_explicit_negative","broad_negative_history",
            "recorded_age","age_original_supported","birth_year_status","verified_age_group","ivt_documentation",
            "evt_documentation","smoking_documentation","alcohol_documentation","summary_mrs","summary_mrs_conflict","summary_mrs_invalid_mentions",
            "acute_support_wording","acute_followup_conflict","condition_information_count"}
    for key in list(row):
        if key in legacy or key.startswith(("history_","history_code_","exam_")):row.pop(key)
    ss = segments(record) if evidence_segments is None else evidence_segments
    for s in ss: s["_folded"] = folded(s["text"])
    evidence = []
    def cite(variable, value, s, rule, timing="unspecified"):
        evidence.append({"patient_id": row["patient_id"], "encounter_id": row["encounter_id"],
                         "variable": variable, "value": value, "evidence_id": s["evidence_id"],
                         "field": s["field"], "section": s["section"], "quote": s["text"],
                         "rule": rule, "timing": timing, "method": "rule"})

    # Age uses only deidentified data. No original JSON or Excel is consulted.
    narrative_ages = set()
    for s in ss:
        if s["field"] == "clinicalNote":
            for m in re.finditer(r"(?:benh nhan|nguoi benh|bn)\s+(?:nam|nu)?\s*(\d{1,3})\s*tuoi\b", s["_folded"]):
                if 0 <= int(m[1]) <= 110: narrative_ages.add(int(m[1]))
    year = record.get("birth_year_resolved")
    admit = row["admit_time"]
    age = admit.year-year if admit and year and 0 <= admit.year-year <= 110 else math.nan
    age_basis = "Deidentified birth year" if math.isfinite(age) else "Unknown"
    if len(narrative_ages) == 1:
        narrative = next(iter(narrative_ages))
        if not math.isfinite(age): age, age_basis = narrative, "Explicit narrative age"
        elif abs(age-narrative) > 1: age, age_basis = math.nan, "Conflicting birth-year/narrative age"
    elif len(narrative_ages) > 1:
        age, age_basis = math.nan, "Conflicting narrative ages"
    row.update(age=age, age_basis=age_basis, age_conflict="Conflicting" in age_basis,
               age_group="<50" if age < 50 else "50-64" if age < 65 else "65-79" if age < 80 else "80+" if age <= 110 else "Unknown")
    if row.get("bmi_disagreement"): row["bmi"] = math.nan

    # All personal clinical versions contribute; repeated text is not a vote.
    for name, (_, _, codes) in CONDITIONS.items():
        observations = []
        for s in ss:
            if not personal(s) or s["section"] in ("imaging", "referral"): continue
            for m in PATTERNS[name].finditer(s["_folded"]):
                state = assertion(s["_folded"], m)
                if state in ("Present", "Absent"):
                    observations.append(state); cite("status_"+name, state, s, "personal_condition_mention", s["section"])
        # ICDs affirm recorded diagnosis; never infer absence from missing codes.
        coded = any(c.startswith(tuple(codes)) for c in code_list(record.get("icdSubCode")) + code_list(record.get("icdCode")))
        row["coded_"+name]=coded
        if coded:
            observations.append("Present")
            evidence.append({"patient_id":row["patient_id"],"encounter_id":row["encounter_id"],"variable":"status_"+name,"value":"Present","evidence_id":"code_"+name,"field":"icdCode / icdSubCode","section":"coded_diagnosis","quote":";".join(code_list(record.get("icdCode"))+code_list(record.get("icdSubCode"))),"rule":"diagnosis_code","timing":"encounter","method":"rule"})
        status = states(observations)
        # A denied PRE-existing history and an encounter diagnosis can represent
        # newly diagnosed disease. Keep a flag rather than erase the diagnosis.
        row["status_"+name] = status
        row["documented_"+name] = status == "Documented"

    prior, first, recurrence, dates = [], [], [], []
    acute_support, acute_uncertain, focal, onset, followup = [], [], [], [], []
    onset_dates = set()
    for s in ss:
        if not personal(s): continue
        t = s["_folded"]
        if s["field"] in ("hospitalizationReason", "pathologicalProcess") and FOLLOWUP.search(t): followup.append(s)
        if s["field"] in ("hospitalizationReason","pathologicalProcess") and re.search(r"khong (?:co )?trieu chung moi|di chung.{0,30}on dinh|nhu cu|khong thay doi",t):followup.append(s)
        for m in STROKE.finditer(t):
            state = assertion(t, m)
            history = s["section"] in ("history", "history_field")
            old = old_context(t, m, s, admit)
            if state == "Absent" and (history or re.search(r"tien su|truoc day|da tung", t[max(0,m.start()-40):m.end()+20])):
                prior.append("Absent"); cite("prior_stroke", "Absent", s, "stroke_specific_denial", "historical")
            if state == "Present" and old and s["section"] not in ("imaging", "referral"):
                prior.append("Present"); cite("prior_stroke", "Present", s, "explicit_personal_old_stroke", "historical")
                date, precision = dated_reference(t, m)
                lower_date=parse_date(date if precision=="day" else date+"-01" if precision=="month" else date+"-01-01") if date else None
                if date and (not admit or (lower_date and lower_date<=admit)) and (not year or int(date[:4])>=year):
                    dates.append((date, precision)); cite("previous_stroke_date", date, s, "stroke_attached_date", "historical")
        r = RECURRENT.search(t)
        if r and not PREVENTION.search(t[max(0,r.start()-60):r.end()]) and assertion(t, r) == "Present":
            prior.append("Present"); cite("prior_stroke", "Present", s, "repeated_stroke_statement", "historical")
            if s["section"] not in ("history", "history_field", "imaging", "referral") and not OLD.search(r.group()):
                recurrence.append(s); cite("explicit_recurrent", True, s, "actual_recurrence_statement", "current")
        f = FIRST.search(t)
        if f and assertion(t, f) == "Present" and s["section"] not in ("history","history_field","imaging","referral") and not OLD.search(f.group()) and not re.search(r"vao vien|nhap vien|kham",f.group()) and not PREVENTION.search(t[max(0,f.start()-35):f.end()]):
            first.append(s); cite("explicit_first", True, s, "first_ever_stroke_statement", "current")
        # Imaging can establish current acute tissue injury, not old clinical history.
        if s["section"] != "referral":
            for m in ACUTE.finditer(t):
                if OLD.search(m.group()): continue
                state = assertion(t, m)
                if state == "Present" and not (s["section"] == "history" and not ONSET.search(t)):
                    acute_support.append(s); cite("acute_evidence", True, s, "acute_stroke_wording", "current")
                elif state == "Uncertain": acute_uncertain.append(s)
        current = s["section"] not in ("history", "history_field", "family", "referral", "imaging")
        if current:
            for m in FOCAL.finditer(t):
                if assertion(t,m) == "Present" and not OLD.search(t[max(0,m.start()-35):m.end()+35]): focal.append(s)
            if row["stroke_type"] in ("Subarachnoid hemorrhage","Intracerebral hemorrhage"):
                for m in re.finditer(r"\bdau dau\b",t):
                    if assertion(t,m)=="Present" and not OLD.search(t[max(0,m.start()-35):m.end()+30]):focal.append(s)
            for m in ONSET.finditer(t):
                if assertion(t,m)=="Present":onset.append(s)
        # Exact dated onset only; an admission timestamp is never substituted.
        if current and s["field"] in ("clinicalNote","pathologicalProcess") and re.search(r"khoi phat|dot ngot|xuat hien", t) and not OLD.search(t[:70]):
            for m in re.finditer(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b",t):
                local=t[max(0,m.start()-90):m.start()]
                triggers=list(re.finditer(r"khoi phat|dot ngot|xuat hien",local))
                after=t[m.end():m.end()+65]
                forward=list(re.finditer(r"khoi phat|dot ngot|xuat hien",after))
                preceding=bool(triggers and assertion(local,triggers[-1])=="Present" and not re.search(r"chup|\bmri\b|\bclvt\b|xet nghiem",local[triggers[-1].end():]))
                following=bool(forward and assertion(after,forward[0])=="Present" and not re.search(r"chup|\bmri\b|\bclvt\b|xet nghiem",after[:forward[0].start()]))
                if not (preceding or following):continue
                date = parse_date(m.group())
                if date and admit and 0 <= (admit-date).days <= 60: onset_dates.add(date.strftime("%Y-%m-%d"))
    sequela_code=False
    for c in code_list(record.get("icdSubCode")) + code_list(record.get("icdCode")):
        if re.match(r"I69\.[0-4](?:\D|$)", c):
            sequela_code=True
            evidence.append({"patient_id":row["patient_id"],"encounter_id":row["encounter_id"],"variable":"stroke_sequela_code","value":True,"evidence_id":"code_stroke_sequela","field":"icdCode / icdSubCode","section":"coded_diagnosis","quote":c,"rule":"stroke_specific_sequela_code","timing":"Sequela recorded; not proof of an event before the current acute episode","method":"rule"})
    primary = stroke_type(record.get("icdCode"))
    stroke_code = primary in ("Ischemic stroke", "Intracerebral hemorrhage", "Subarachnoid hemorrhage", "Unspecified stroke")
    secondary_stroke=any(c[:3] in ("I60","I61","I63","I64") for c in code_list(record.get("icdSubCode")))
    row["stroke_type_source"]="Primary discharge diagnosis code"
    if not stroke_code and secondary_stroke:
        row["stroke_type"]=stroke_type(record.get("icdSubCode"));row["stroke_type_source"]="Secondary discharge stroke code"
    # Positive acute wording alone in a history field must not recast an old visit.
    supported = bool(acute_support or recurrence or first or (stroke_code and focal and onset))
    if followup and not recurrence:
        acute_status = "Past stroke / follow-up"
    elif supported and (stroke_code or secondary_stroke):
        acute_status = "Acute stroke supported"
    elif supported and not stroke_code:
        acute_status = "Suspected / conflicting"
    elif stroke_code:
        acute_status = "Stroke-coded; timing unclear"
    elif acute_uncertain:
        acute_status = "Suspected / conflicting"
    elif primary == "Stroke sequelae":
        acute_status = "Past stroke / follow-up"
    elif clean_text(record.get("icdCode")):
        acute_status = "Current nonstroke diagnosis"
    else:
        acute_status = "Insufficient information"
    prior_status = states(prior)
    if sequela_code and prior_status=="Unknown" and acute_status!="Acute stroke supported":prior_status="Documented"
    if first and prior_status == "Documented": prior_status = "Conflicting"
    if acute_status != "Acute stroke supported": course = "Not applicable"
    elif prior_status == "Documented" or recurrence: course = GROUPS[1]
    elif prior_status == "Reported absent" or first: course = GROUPS[0]
    else: course = GROUPS[2]
    if prior_status == "Conflicting": course = GROUPS[2] if acute_status == "Acute stroke supported" else "Not applicable"
    date, precision = max(dates, key=lambda x:x[0]) if dates and prior_status == "Documented" else (None,"unknown")
    row.update(prior_stroke_status=prior_status, acute_status=acute_status, recurrence_group=course,
               explicit_recurrent=bool(recurrence), explicit_first=bool(first), stroke_code=stroke_code,
               previous_stroke_date=date, previous_stroke_date_precision=precision,
               onset_date=next(iter(onset_dates)) if len(onset_dates)==1 else None,
               onset_date_conflict=len(onset_dates)>1, followup_wording=bool(followup),
               has_acute_wording=bool(acute_support), has_neurological_onset=bool(focal and onset),
               secondary_stroke_code=secondary_stroke,
               stroke_sequela_code=sequela_code,
               evidence_method="rule", llm_fields_applied="", llm_conflicts="")

    for name, (label, pattern) in SYMPTOMS.items():
        obs=[]
        for s in ss:
            if not personal(s) or s["section"] in ("history","history_field","imaging","referral"): continue
            for m in pattern.finditer(s["_folded"]):
                if OLD.search(s["_folded"][max(0,m.start()-35):m.end()+30]): continue
                a=assertion(s["_folded"],m)
                obs.append(a)
                if a in ("Present","Absent"):cite("symptom_"+name,a,s,"current_symptom",s["section"])
        row["symptom_"+name]=states(obs)

    for habit,pattern in [("smoking",r"hut (?:thuoc|thuoc la|thuoc lao)|\bthuoc la\b"),("alcohol",r"uong (?:ruou|bia)|\bruou bia\b|\bnghien ruou\b")]:
        obs=[]
        for s in ss:
            if not personal(s) or s["section"] in ("imaging","referral"):continue
            t=s["_folded"]
            for m in re.finditer(pattern,t):
                a=assertion(t,m)
                if a=="Present" and (re.search(r"da (?:bo|ngung)|tung|truoc day",t[max(0,m.start()-25):m.start()]) or re.search(r"da (?:bo|ngung)|ngung hut",t[m.end():m.end()+60])): a="Former"
                if a in ("Present","Absent","Former"):
                    obs.append(a);cite(habit,a,s,"personal_habit",s["section"])
        row[habit]="Conflicting" if "Present" in obs and "Absent" in obs else "Use documented" if "Present" in obs else "Former use documented" if "Former" in obs else "Non-use reported" if "Absent" in obs else "Unknown"

    score_values={k:set() for k in ["nihss_admission","nihss_recorded","gcs_admission","gcs_recorded","mrs_premorbid","mrs_discharge","mrs_recorded"]}
    for s in ss:
        if not personal(s):continue
        t=s["_folded"]
        for m in re.finditer(r"\b(nihss|gcs|glasgow|mrs|rankin)\s*(?:score|diem)?\s*[:=\-]?\s*(\d{1,2})(?!\d|[.,]\d|\s*[-–]\s*\d)",t):
            label="gcs" if m[1]=="glasgow" else "mrs" if m[1]=="rankin" else m[1]
            value=int(m[2]);low,high={"nihss":(0,42),"gcs":(3,15),"mrs":(0,6)}[label]
            if not low<=value<=high:continue
            context=t[max(0,m.start()-80):m.end()+35]
            if label=="mrs" and (s["section"] in ("history","history_field") or re.search(r"truoc (?:dot quy|khoi phat)|dot quy (?:nao )?cu|tien su",context)):
                key="mrs_premorbid"
            elif label=="mrs" and (s["section"]=="discharge" or re.search(r"(?:luc|khi) ra vien|ra vien.{0,15}mrs|mrs.{0,12}(?:luc|khi) ra vien",context)):
                key="mrs_discharge"
            elif label in ("nihss","gcs") and (s["section"]=="admission" or re.search(r"luc vao|khi vao|nhap vien",context)):
                key=label+"_admission"
            else:key=label+"_recorded"
            score_values[key].add(value);cite(key,value,s,"explicit_score_timing" if "recorded" not in key else "untimed_score",key)
    for key,values in score_values.items():
        row[key]=next(iter(values)) if len(values)==1 else math.nan
        row[key+"_conflict"]=len(values)>1

    for name,(_,pattern) in CARE.items():
        obs=[]
        for s in ss:
            if not personal(s) or s["section"] in ("history","history_field","imaging","referral"):continue
            t=s["_folded"]
            for m in pattern.finditer(t):
                left=t[max(0,m.start()-75):m.start()];after=t[m.end():m.end()+35]
                left=re.split(r"[,;]|\bnhung\b|\btuy nhien\b",left)[-1]
                if re.search(r"(?:khong|chua).{0,30}$",left) or re.search(r"chong chi dinh|qua cua so|tu choi",left+after):state="Not performed explicitly"
                elif re.search(r"du kien|can nhac|de nghi|chi dinh|chuyen.{0,20}(?:de|tap)|khuyen|hen|tu van",left):state="Planned / recommended"
                elif re.search(r"\bchuyen\b",left):state="Mention; delivery unclear"
                elif re.search(r"(?:da|duoc|tien hanh|thuc hien|can thiep|truyen|dang dung|duy tri|dieu tri bang|dieu tri voi|ke don|cho dung).{0,55}$",left):state="Performed / prescribed documented"
                elif name=="rehabilitation" and re.search(r"\bvao\b|\bdang\b",left) and re.search(r"dieu tri|tap",after):state="Performed / prescribed documented"
                else:state="Mention; delivery unclear"
                obs.append(state);cite(name,state,s,"treatment_assertion",s["section"])
        delivered="Performed / prescribed documented" in obs
        denied="Not performed explicitly" in obs
        row[name]="Conflicting" if delivered and denied else "Performed / prescribed documented" if delivered else "Not performed explicitly" if denied else "Planned / recommended" if "Planned / recommended" in obs else "Mention; delivery unclear" if obs else "Unknown"

    # Legacy lab values remain explicitly untimed. Short unit assumptions are
    # withheld from main numeric summaries, rather than guessed by magnitude.
    for name in LABS:
        if row.get(f"lab_{name}_short_unit_assumptions",0): row["lab_"+name]=math.nan
    for name,(_,pattern) in EXTRA_DOMAINS.items():
        obs=[]
        for s in ss:
            if not personal(s) or s["section"] in ("imaging","referral"):continue
            for m in pattern.finditer(s["_folded"]):
                a=assertion(s["_folded"],m)
                if a in ("Present","Absent"):obs.append(a);cite("domain_"+name,a,s,"recorded_clinical_domain",s["section"])
        row["domain_"+name]=states(obs)
    row["documented_condition_count"]=sum(row["status_"+k]=="Documented" for k in CONDITIONS)
    row["condition_unknown_count"]=sum(row["status_"+k] in ("Unknown","Conflicting") for k in CONDITIONS)
    row["review_reasons"]="; ".join(x for x,flag in [
        ("Material source conflict",row["quarantined"]),("Stroke history conflict",prior_status=="Conflicting"),
        ("Stroke timing unresolved",acute_status in ("Stroke-coded; timing unclear","Suspected / conflicting")),
        ("First/recurrent status unresolved",course==GROUPS[2]),("Age conflict",row["age_conflict"]),
        ("First/recurrent label requires clinical adjudication",course in GROUPS[:2]),
        ("Onset date conflict",row["onset_date_conflict"]),("Outcome conflict",row["death_field_disagreement"]),
        ("Invalid recorded vital sign",bool(row["invalid_vital_fields"])),("BMI conflict",row["bmi_disagreement"]),
        ("Negative hospital stay",row["negative_length_of_stay"]),
    ] if flag)
    return row, [{k:v for k,v in s.items() if k!="_folded"} for s in ss], evidence
