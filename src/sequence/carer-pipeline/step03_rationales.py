"""
Step 03 — Generate Clinical Rationales with an OpenAI-compatible chat model

Builds Chain-of-Thought prompts from patient data + retrieved docs,
then calls a configurable OpenAI-compatible backend to generate
clinical reasoning per patient.

Input:  <o>/patients_with_docs.jsonl  (from step02)
Output: <o>/rationales.jsonl          (patient_id → rationale text)

Prompt structure (from CARER paper Figure 8, Section 3.3):
  INSTRUCTION = system context + T_v + T_p + T_f
  PATIENT INPUT = demographics + visit-by-visit (ICD + labs + notes)
  RETRIEVED DOCS = appended AFTER all visits (Figure 9)
  R = GPT(INSTRUCTION, PATIENT_INPUT, RETRIEVED_DOCS)

Context management for the selected model:
  - max_tokens (output) = 2048 -> leaves ~14K for input
  - Truncation priority: notes first, then docs, then lab values
"""

import os
import json
import time
import argparse
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

def _load_env_file(path: Path) -> bool:
    """Minimal .env loader so step03 does not depend on python-dotenv."""
    if not path.exists():
        return False

    loaded = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value
            loaded = True
    return loaded


def load_env_vars() -> None:
    """Load env vars from common .env locations, preferring existing env."""
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[2]
    search_paths = [
        Path.cwd() / ".env",
        repo_root / ".env",
        script_dir / ".env",
    ]

    try:
        from dotenv import load_dotenv
        for path in search_paths:
            if path.exists():
                load_dotenv(dotenv_path=path, override=False)
    except ImportError:
        pass

    for path in search_paths:
        _load_env_file(path)


load_env_vars()


# ======================================================================
# Token estimation (approximate, for budget management)
# ======================================================================

CHARS_PER_TOKEN = 4  # ~4 chars/token for English clinical text

def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 chars per token for English clinical text."""
    return len(text) // CHARS_PER_TOKEN + 1


def _load_lab_range_map(cfg: dict) -> dict:
    items = cfg.get("preprocess", {}).get("lab_items", [])
    out = {}
    for item in items:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        low = item.get("low")
        high = item.get("high")
        try:
            low = float(low) if low is not None else None
            high = float(high) if high is not None else None
        except (TypeError, ValueError):
            low, high = None, None
        out[name] = {"low": low, "high": high, "unit": str(item.get("unit", "")).strip()}
    return out


def _humanize_lab_name(name: str) -> str:
    text = str(name).strip().replace("_", " ")
    aliases = {
        "hba1c": "HbA1c",
        "ldl c": "LDL cholesterol",
        "hdl c": "HDL cholesterol",
        "aptt": "aPTT",
        "pt": "PT",
        "inr": "INR",
        "c reactive protein": "C-reactive protein",
    }
    return aliases.get(text.lower(), text)


def _visit_diagnosis_names(visit: dict) -> list[str]:
    if visit.get("icd9_names"):
        return [str(name).strip() for name in visit.get("icd9_names", []) if str(name).strip()]
    names = []
    for rec in visit.get("diagnoses_icd", []):
        name = str(rec.get("name", "")).strip()
        if name:
            names.append(name)
    return names


def _verbalize_lab(lab: dict, lab_ranges: dict) -> Optional[str]:
    if "verbalized" in lab:
        return str(lab.get("verbalized", "")).strip() or None

    name = str(lab.get("name", "")).strip()
    if not name:
        return None
    value = lab.get("value")
    unit = str(lab.get("unit", "")).strip() or lab_ranges.get(name, {}).get("unit", "")
    value_text = str(value).strip()
    if not value_text:
        return None

    relation = None
    try:
        value_f = float(value)
        low = lab_ranges.get(name, {}).get("low")
        high = lab_ranges.get(name, {}).get("high")
        if high is not None and value_f > high:
            relation = "above reference range"
        elif low is not None and value_f < low:
            relation = "below reference range"
        elif low is not None or high is not None:
            relation = "within recorded range"
    except (TypeError, ValueError):
        relation = None

    text = f"{_humanize_lab_name(name)}: {value_text}"
    if unit:
        text += f" {unit}"
    if relation:
        text += f" ({relation})"
    return text


def _visit_note_text(visit: dict) -> str:
    if visit.get("clinical_notes"):
        return str(visit.get("clinical_notes", "")).strip()

    notes = visit.get("notes", {}) or {}
    parts = []
    discharge = str(notes.get("discharge", "")).strip()
    radiology = str(notes.get("radiology", "")).strip()
    if discharge:
        parts.append(f"[discharge]\n{discharge}")
    if radiology:
        parts.append(f"[radiology]\n{radiology}")
    return "\n\n".join(parts)


# ======================================================================
# Prompt template — matching CARER paper Figure 8 (Appendix B)
# ======================================================================

INSTRUCTION_TEMPLATE = (
    "You are given a list of hospital admissions information of a patient, "
    "sorted by admissions time. The information includes the patient's "
    "demographic, diagnoses and lab values and some clinical note segments. "
    "You are required to summarize the health status and progression of "
    "that patient visit by visit in less than 2000 words.\n\n"
    "1. Visit-level reasoning: First, analyze the information from each "
    "visit separately. Look through their diagnosed diseases and summarize "
    "the main conditions they are suffering from. Next, take a look at some "
    "of the lab values, pay attention to abnormal or fluctuating lab values, "
    "generate knowledge on the typical range of those lab values, and what "
    "the patients' results indicate about their health.\n\n"
    "2. Progression Reasoning: Afterward, summarize and analyze the health "
    "progression of the patient's in-between visits. Pay attention to which "
    "types of conditions are persistent, which types of conditions are cured, "
    "which types are emerging, and the progression of lab values, especially "
    "abnormal ones, and generate reasoning on what those progressions mean "
    "to their health condition. Finally, draw the most important conclusions "
    "on the patients' health state.\n\n"
    "Structure your answer in the following format:\n"
    "[Start Visit-level reasoning]\n"
    "- Visit 1 (Reasoning on visit 1)\n"
    "- Visit 2 (Reasoning on visit 2)\n"
    "...\n"
    "- Visit n (Reasoning on visit n)\n"
    "[End Visit-level reasoning]\n"
    "[Start Progression Reasoning]\n"
    "Persistent Conditions: (Reasoning on persistent conditions)\n\n"
    "Emerging Conditions: (Reasoning on emerging conditions)\n\n"
    "Resolved Conditions: (Reasoning on resolved conditions)\n\n"
    "Lab values progression: (Reasoning on lab values progression)\n\n"
    "Conclusion: (Final conclusion)\n"
    "[End Progression Reasoning]"
)


# ======================================================================
# Prompt construction — follows paper Figure 9 structure
# ======================================================================

def format_demographics(visits: list) -> str:
    if not visits:
        return ""
    # Age from visits[0] — the prompt says "at the first visit, they were X years old".
    # Race/gender are stable across visits so also taken from visits[0].
    d = visits[0].get("demographics", {})
    race = d.get("race", "unknown").lower()
    sex = str(d.get("sex", d.get("gender", ""))).upper()
    gender = "male" if sex == "M" else "female"
    age = d.get("age", "unknown")
    return (f"Demographic: Patient is a {race} {gender}. "
            f"At the first visit, they were {age} years old.\n")


def format_visit_data(visit: dict, num: int, lab_ranges: dict, note_char_limit: int = 2000) -> str:
    parts = [f"Visit {num}"]

    names = _visit_diagnosis_names(visit)
    if names:
        parts.append("ICD Diagnoses: Patient was diagnosed with the following:")
        for name in names:
            parts.append(f"  \u2022 {name}")

    labs = visit.get("lab_values", []) or visit.get("labs", [])
    if labs:
        parts.append("Lab values: The patients recorded the following lab values:")
        for l in labs:
            verbalized = _verbalize_lab(l, lab_ranges)
            if verbalized:
                parts.append(f"  \u2022 {verbalized}")

    note = _visit_note_text(visit)
    if note and len(note) > 50:
        truncated = note[:note_char_limit]
        if len(note) > note_char_limit:
            truncated += "..."
        parts.append(f"Some clinical notes available during this visit:\n{truncated}")

    return "\n".join(parts)


def collect_retrieved_docs(visits: list, token_limit: int = 2000) -> str:
    """Collect unique docs from all visits; place AFTER visits (paper Figure 9).

    token_limit: total token budget for all docs combined.
    Chars per doc = token_limit * CHARS_PER_TOKEN / n_docs,
    floored at 100 so every doc gets at least a title + one sentence.
    """
    all_docs = []
    seen = set()
    for v in visits:
        for doc in v.get("retrieved_docs", []):
            name = doc.get("disease_name", "")
            if name not in seen:
                seen.add(name)
                all_docs.append(doc)

    if not all_docs:
        return ""

    chars_per_doc = max(100, (token_limit * CHARS_PER_TOKEN) // len(all_docs))

    parts = ["The following are some retrieved relevant documents:"]
    for doc in all_docs:
        text = doc.get("text", "")[:chars_per_doc]
        parts.append(f"  \u2022 {doc['disease_name']}: {text}")

    return "\n".join(parts)


def build_prompt(patient: dict,
                 lab_ranges: dict,
                 notes_tokens_per_visit: int = 500,
                 docs_tokens_total: int = 2000,
                 max_input_tokens: int = 13000) -> tuple:
    """
    Build (system_prompt, user_prompt, token_breakdown) for one patient.

    Explicit segment token limits (all configurable in config.yaml):
      instruction        : ~600  (measured at runtime, fixed)
      demographics       : ~20   (tiny, always kept)
      ICD + labs         : variable, always kept in full
      notes_per_visit    : notes_tokens_per_visit tokens per visit  (default 500)
      docs_total         : docs_tokens_total tokens across all docs (default 2000)
      output (reserved)  : max_tokens in config                     (default 2048)

    Returns: (instruction, user_prompt, breakdown_dict)
      breakdown_dict has keys: instr, demo, visits, docs, total, truncated
    """
    visits = patient.get("input_visits", [])

    instruction = INSTRUCTION_TEMPLATE
    instr_tokens = estimate_tokens(instruction)
    demographics = format_demographics(visits)
    demo_tokens  = estimate_tokens(demographics)

    # Notes: each visit gets up to notes_tokens_per_visit tokens for its note.
    note_chars_per_visit = notes_tokens_per_visit * CHARS_PER_TOKEN
    visit_texts = []
    for i, v in enumerate(visits):
        visit_texts.append(
            format_visit_data(v, i + 1, lab_ranges=lab_ranges, note_char_limit=note_chars_per_visit)
        )

    patient_data = (
        demographics +
        "The following is this patient's diagnosis and treatment history:\n\n" +
        "\n\n".join(visit_texts)
    )
    visits_tokens = estimate_tokens(patient_data) - demo_tokens

    # Docs: fixed token budget shared across all unique retrieved docs.
    retrieved      = collect_retrieved_docs(visits, token_limit=docs_tokens_total)
    docs_tokens    = estimate_tokens(retrieved) if retrieved else 0

    user_prompt = patient_data
    if retrieved:
        user_prompt += "\n\n" + retrieved

    # Safety hard-truncate: catches edge cases where ICD+labs alone are
    # unusually large (many diagnoses / many lab values across many visits).
    truncated = False
    total_tokens = instr_tokens + estimate_tokens(user_prompt)
    if total_tokens > max_input_tokens:
        max_chars = (max_input_tokens - instr_tokens) * CHARS_PER_TOKEN
        user_prompt = user_prompt[:max_chars].rstrip() + "\n[...truncated]"
        total_tokens = max_input_tokens
        truncated = True

    breakdown = {
        "instr":     instr_tokens,
        "demo":      demo_tokens,
        "visits":    visits_tokens,
        "docs":      docs_tokens,
        "total":     total_tokens,
        "truncated": truncated,
    }
    return instruction, user_prompt, breakdown


def format_breakdown(breakdown: dict) -> str:
    t = breakdown["total"]
    flag = " ⚠ TRUNCATED" if breakdown["truncated"] else ""
    return (
        f"tokens: instr={breakdown['instr']} demo={breakdown['demo']} "
        f"visits={breakdown['visits']} docs={breakdown['docs']} "
        f"total={t}{flag}"
    )


class GatewayRequestError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None,
                 response_body: str = "", error_type: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body
        self.error_type = error_type


def _curl_like_headers(content_type: bool = True, api_key: Optional[str] = None) -> dict:
    headers = {
        "Accept": "*/*",
        "User-Agent": "curl/8.5.0",
    }
    if content_type:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _gateway_request_urllib(method: str, url: str, payload: Optional[dict],
                            timeout: int, api_key: Optional[str]) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = _curl_like_headers(content_type=payload is not None, api_key=api_key)
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                raise GatewayRequestError(
                    f"Invalid JSON response: {e}",
                    status_code=getattr(resp, "status", None),
                    response_body=raw,
                    error_type=type(e).__name__,
                )
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        raise GatewayRequestError(
            f"HTTP Error {e.code}: {e.reason}",
            status_code=e.code,
            response_body=raw,
            error_type=type(e).__name__,
        )
    except Exception as e:
        raise GatewayRequestError(
            str(e),
            response_body="",
            error_type=type(e).__name__,
        )


def _gateway_request_curl(method: str, url: str, payload: Optional[dict],
                          timeout: int, api_key: Optional[str]) -> dict:
    cmd = [
        "curl",
        "-sS",
        "--max-time", str(timeout),
        "-X", method.upper(),
    ]
    for key, value in _curl_like_headers(content_type=payload is not None, api_key=api_key).items():
        cmd.extend(["-H", f"{key}: {value}"])
    if payload is not None:
        cmd.extend(["-d", json.dumps(payload, ensure_ascii=False)])
    cmd.extend(["-w", "\n__HTTP_STATUS__:%{http_code}", url])

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as e:
        raise GatewayRequestError(str(e), error_type=type(e).__name__)

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    marker = "\n__HTTP_STATUS__:"
    if marker in stdout:
        raw_body, status_text = stdout.rsplit(marker, 1)
        try:
            status_code = int(status_text.strip())
        except ValueError:
            status_code = None
    else:
        raw_body = stdout
        status_code = None

    if proc.returncode != 0:
        raise GatewayRequestError(
            f"curl exit code {proc.returncode}",
            status_code=status_code,
            response_body=(raw_body + ("\n" + stderr if stderr else ""))[:4000],
            error_type="CurlError",
        )
    if status_code is not None and status_code >= 400:
        raise GatewayRequestError(
            f"HTTP Error {status_code}",
            status_code=status_code,
            response_body=(raw_body + ("\n" + stderr if stderr else ""))[:4000],
            error_type="HTTPError",
        )
    try:
        return json.loads(raw_body)
    except json.JSONDecodeError as e:
        raise GatewayRequestError(
            f"Invalid JSON response: {e}",
            status_code=status_code,
            response_body=(raw_body + ("\n" + stderr if stderr else ""))[:4000],
            error_type=type(e).__name__,
        )


def _chat_completion_request(base_url: str, payload: dict, *,
                             transport: str, timeout: int,
                             api_key: Optional[str]) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    if transport == "curl":
        return _gateway_request_curl("POST", url, payload, timeout, api_key)
    return _gateway_request_urllib("POST", url, payload, timeout, api_key)


def _extract_rationale_and_usage(resp_json: dict) -> tuple[str, Optional[int], Optional[int]]:
    choices = resp_json.get("choices") or []
    if not choices:
        return "", None, None

    message = choices[0].get("message") or {}
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning") or "").strip()

    if content and reasoning and content != reasoning:
        rationale = reasoning + "\n\n" + content
    else:
        rationale = content or reasoning

    usage = resp_json.get("usage") or {}
    tokens_in = usage.get("prompt_tokens")
    tokens_out = usage.get("completion_tokens")
    return rationale, tokens_in, tokens_out


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate rationales with an OpenAI-compatible chat model"
    )
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--resume",    action="store_true",
                        help="Resume from existing rationales file")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Build prompts and print token breakdown — no API calls")
    parser.add_argument("--patient",   default=None,
                        help="Process only this patient_id (string)")
    parser.add_argument("--max-patients", type=int, default=None,
                        help="Optional cap after loading/filtering patients.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["paths"]["output"]
    rat_cfg = cfg["rationale"]
    lab_ranges = _load_lab_range_map(cfg)

    model_name      = rat_cfg["model"]
    max_output      = rat_cfg["max_tokens"]
    max_context     = rat_cfg.get("max_context", 16385)
    max_input_tokens = max_context - max_output - 200

    prompt_kwargs = dict(
        notes_tokens_per_visit = rat_cfg.get("notes_tokens_per_visit", 500),
        docs_tokens_total      = rat_cfg.get("docs_tokens_total", 2000),
        max_input_tokens       = max_input_tokens,
    )

    input_path = os.path.join(out_dir, "patients_with_docs.jsonl")
    patients = []
    with open(input_path) as f:
        for line in f:
            patients.append(json.loads(line))

    # Filter to single patient if requested
    if args.patient:
        patients = [p for p in patients if str(p["patient_id"]) == str(args.patient)]
        if not patients:
            print(f"ERROR: patient_id '{args.patient}' not found in {input_path}")
            return
    if args.max_patients is not None:
        patients = patients[:args.max_patients]

    print(f"Loaded {len(patients)} patient(s)")
    print(f"Context: {max_context} total | {max_input_tokens} input | {max_output} output")

    # ── Dry-run: build prompts, print breakdown, save to prompts.jsonl ────────
    if args.dry_run:
        print("\n=== DRY RUN — no API calls ===\n")
        prompts_path = os.path.join(out_dir, "prompts_dryrun.jsonl")
        total_tokens_all = 0
        truncated_count  = 0
        with open(prompts_path, "w") as fp:
            for p in patients:
                pid = p["patient_id"]
                instr, user, bd = build_prompt(p, lab_ranges=lab_ranges, **prompt_kwargs)
                total_tokens_all += bd["total"]
                if bd["truncated"]:
                    truncated_count += 1
                flag = " ⚠ TRUNCATED" if bd["truncated"] else ""
                print(f"  pid={pid}  {format_breakdown(bd)}{flag}")
                fp.write(json.dumps({
                    "patient_id":  pid,
                    "breakdown":   bd,
                    "system":      instr,
                    "user":        user,
                }) + "\n")
        avg = total_tokens_all // max(len(patients), 1)
        print(f"\n  Patients     : {len(patients)}")
        print(f"  Avg tokens   : {avg}")
        print(f"  Truncated    : {truncated_count}")
        backend = rat_cfg.get("backend", "openai")
        if backend == "openai":
            est_cost_input  = total_tokens_all * 0.50 / 1_000_000
            est_cost_output = len(patients) * max_output * 1.50 / 1_000_000
            print(f"  Est. cost    : ${est_cost_input + est_cost_output:.2f} "
                  f"(input ${est_cost_input:.2f} + output ${est_cost_output:.2f})")
        else:
            print("  Est. cost    : local/OpenAI-compatible backend configured; "
                  "token billing estimate skipped")
        print(f"\n  Prompts saved → {prompts_path}")
        return

    # ── Live run ───────────────────────────────────────────────────────────────
    backend = rat_cfg.get("backend", "openai")
    base_url = rat_cfg.get("base_url") or ("https://api.openai.com/v1" if backend == "openai" else None)
    api_key_env = rat_cfg.get("api_key_env", "OPENAI_API_KEY")
    api_key = rat_cfg.get("api_key") or os.environ.get(api_key_env)
    require_api_key = rat_cfg.get("require_api_key", backend == "openai")
    transport = rat_cfg.get("transport") or ("curl" if backend == "openai_compatible" else "urllib")
    request_timeout = int(rat_cfg.get("request_timeout_sec", 180))

    if require_api_key and not api_key:
        print(f"ERROR: Set {api_key_env} in environment or .env file")
        return
    if not base_url:
        print("ERROR: rationale.base_url must be set for this backend")
        return

    print(f"Backend: {backend} | model={model_name}"
          + (f" | base_url={base_url}" if base_url else "")
          + f" | transport={transport}")

    output_path  = os.path.join(out_dir, "rationales.jsonl")
    prompts_path = os.path.join(out_dir, "prompts.jsonl")
    completed = set()
    if args.resume and os.path.exists(output_path):
        skipped_bad_lines = 0
        with open(output_path) as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    skipped_bad_lines += 1
                    continue
                pid = rec.get("patient_id")
                if pid is not None:
                    completed.add(pid)
        msg = f"Resuming: {len(completed)} already done"
        if skipped_bad_lines:
            msg += f" | skipped {skipped_bad_lines} malformed line(s) in existing rationale file"
        print(msg)

    rpm = rat_cfg.get("rate_limit_rpm", 3500)
    delay = 0.0 if not rpm or rpm <= 0 else 60.0 / rpm
    mode    = "a" if args.resume else "w"
    success = errors = 0

    with open(output_path, mode) as fout, \
         open(prompts_path, mode) as pout:

        for patient in tqdm(patients, desc="Generating rationales"):
            pid = patient["patient_id"]
            if pid in completed:
                continue

            instr, user, bd = build_prompt(patient, lab_ranges=lab_ranges, **prompt_kwargs)
            tqdm.write(f"  pid={pid}  {format_breakdown(bd)}")

            # Always save the prompt so you can audit what was sent
            pout.write(json.dumps({
                "patient_id": pid,
                "breakdown":  bd,
                "system":     instr,
                "user":       user,
            }) + "\n")
            pout.flush()

            try:
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": instr},
                        {"role": "user",   "content": user},
                    ],
                    "temperature": rat_cfg["temperature"],
                    "max_tokens": max_output,
                }
                resp_json = _chat_completion_request(
                    base_url,
                    payload,
                    transport=transport,
                    timeout=request_timeout,
                    api_key=api_key if require_api_key else api_key,
                )
                rationale, actual_in, actual_out = _extract_rationale_and_usage(resp_json)
                if actual_in is not None and actual_out is not None:
                    tqdm.write(f"         actual tokens: in={actual_in} out={actual_out}")
                else:
                    tqdm.write("         actual tokens: unavailable from backend")

                fout.write(json.dumps({
                    "patient_id":    pid,
                    "rationale":     rationale,
                    "tokens_in":     actual_in,
                    "tokens_out":    actual_out,
                }) + "\n")
                fout.flush()
                success += 1

            except GatewayRequestError as e:
                body_preview = (e.response_body or "").strip().replace("\n", " ")
                if e.status_code == 429:
                    tqdm.write(f"  ⚠ Rate limit pid={pid}: waiting 60s | body={body_preview[:160]}")
                    time.sleep(60)
                    errors += 1
                    continue

                if e.status_code == 400:
                    tqdm.write(f"  ⚠ Context too long pid={pid}: retrying at half budget")
                    try:
                        half_kwargs = {**prompt_kwargs,
                                       "notes_tokens_per_visit": prompt_kwargs["notes_tokens_per_visit"] // 2,
                                       "docs_tokens_total":      prompt_kwargs["docs_tokens_total"] // 2,
                                       "max_input_tokens":       max_input_tokens // 2}
                        instr2, user2, bd2 = build_prompt(patient, lab_ranges=lab_ranges, **half_kwargs)
                        tqdm.write(f"         retry  {format_breakdown(bd2)}")
                        resp_json = _chat_completion_request(
                            base_url,
                            {
                                "model": model_name,
                                "messages": [
                                    {"role": "system", "content": instr2},
                                    {"role": "user",   "content": user2},
                                ],
                                "temperature": rat_cfg["temperature"],
                                "max_tokens": max_output,
                            },
                            transport=transport,
                            timeout=request_timeout,
                            api_key=api_key if require_api_key else api_key,
                        )
                        rationale2, tokens_in2, tokens_out2 = _extract_rationale_and_usage(resp_json)
                        fout.write(json.dumps({
                            "patient_id": pid,
                            "rationale":  rationale2,
                            "tokens_in":  tokens_in2,
                            "tokens_out": tokens_out2,
                            "retried":    True,
                        }) + "\n")
                        fout.flush()
                        success += 1
                        continue
                    except Exception as e2:
                        tqdm.write(f"  ✗ Retry failed pid={pid}: {str(e2)[:120]}")
                        errors += 1
                        continue

                msg = f"  ✗ Error pid={pid}: {str(e)[:120]}"
                if e.status_code is not None:
                    msg += f" | status={e.status_code}"
                if body_preview:
                    msg += f" | body={body_preview[:160]}"
                tqdm.write(msg)
                errors += 1

            except Exception as e:
                errors += 1
                tqdm.write(f"  ✗ Error pid={pid}: {type(e).__name__}: {str(e)[:160]}")

            if delay > 0:
                time.sleep(delay)

    print(f"\nDone — success={success}  errors={errors}")
    print(f"Rationales → {output_path}")
    print(f"Prompts    → {prompts_path}")


if __name__ == "__main__":
    main()
