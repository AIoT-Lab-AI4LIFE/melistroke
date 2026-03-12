"""
Step 03 — Generate Clinical Rationales with GPT-3.5

Builds Chain-of-Thought prompts from patient data + retrieved docs,
then calls GPT-3.5-turbo to generate clinical reasoning per patient.

Input:  <o>/patients_with_docs.jsonl  (from step02)
Output: <o>/rationales.jsonl          (patient_id → rationale text)

Prompt structure (from CARER paper Figure 8, Section 3.3):
  INSTRUCTION = system context + T_v + T_p + T_f
  PATIENT INPUT = demographics + visit-by-visit (ICD + labs + notes)
  RETRIEVED DOCS = appended AFTER all visits (Figure 9)
  R = GPT(INSTRUCTION, PATIENT_INPUT, RETRIEVED_DOCS)

Context management for GPT-3.5-turbo (16,385 token context):
  - max_tokens (output) = 2048 -> leaves ~14K for input
  - Truncation priority: notes first, then docs, then lab values
"""

import os
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
from tqdm import tqdm

# Load .env file if present (pip install python-dotenv)
# Searches: (1) current working directory, (2) same directory as this script.
# This means the key works whether you run from the repo root or elsewhere.
try:
    from dotenv import load_dotenv
    from pathlib import Path
    load_dotenv()                                          # try cwd first
    load_dotenv(Path(__file__).parent / ".env")           # then script dir
except ImportError:
    pass  # python-dotenv not installed — fall back to environment variables


# ======================================================================
# Token estimation (approximate, for budget management)
# ======================================================================

CHARS_PER_TOKEN = 4  # ~4 chars/token for English clinical text

def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 chars per token for English clinical text."""
    return len(text) // CHARS_PER_TOKEN + 1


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
    gender = "male" if d.get("gender") == "M" else "female"
    age = d.get("age", "unknown")
    return (f"Demographic: Patient is a {race} {gender}. "
            f"At the first visit, they were {age} years old.\n")


def format_visit_data(visit: dict, num: int, note_char_limit: int = 2000) -> str:
    parts = [f"Visit {num}"]

    codes = visit.get("icd9_codes", [])
    names = visit.get("icd9_names", [])
    if codes:
        parts.append("ICD Diagnoses: Patient was diagnosed with the following:")
        for c, n in zip(codes, names):
            parts.append(f"  \u2022 {n}")

    labs = visit.get("lab_values", [])
    if labs:
        parts.append("Lab values: The patients recorded the following lab values:")
        for l in labs:
            parts.append(f"  \u2022 {l.get('verbalized', l['name'])}")

    note = visit.get("clinical_notes", "")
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
            format_visit_data(v, i + 1, note_char_limit=note_chars_per_visit)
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


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate rationales with GPT-3.5")
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--resume",    action="store_true",
                        help="Resume from existing rationales file")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Build prompts and print token breakdown — no API calls")
    parser.add_argument("--patient",   default=None,
                        help="Process only this patient_id (string)")
    parser.add_argument("--workers",   type=int, default=8,
                        help="Number of parallel API threads (default 8)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["paths"]["output"]
    rat_cfg = cfg["rationale"]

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
                instr, user, bd = build_prompt(p, **prompt_kwargs)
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
        est_cost_input  = total_tokens_all * 0.50 / 1_000_000
        est_cost_output = len(patients) * max_output * 1.50 / 1_000_000
        print(f"  Est. cost    : ${est_cost_input + est_cost_output:.2f} "
              f"(input ${est_cost_input:.2f} + output ${est_cost_output:.2f})")
        print(f"\n  Prompts saved → {prompts_path}")
        return

    # ── Live run ───────────────────────────────────────────────────────────────
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY in environment or .env file")
        return

    from openai import OpenAI
    import openai as _openai

    output_path  = os.path.join(out_dir, "rationales.jsonl")
    prompts_path = os.path.join(out_dir, "prompts.jsonl")

    # Load already-completed IDs so we can skip them (resume support).
    # Uses a set for O(1) lookup; written to disk immediately on each success
    # so any crash or Ctrl-C leaves a valid, resumable output file.
    completed = set()
    if os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                try:
                    completed.add(json.loads(line)["patient_id"])
                except Exception:
                    pass
    if completed:
        print(f"Resuming: {len(completed)} already done, "
              f"{len(patients) - len(completed)} remaining")

    todo = [p for p in patients if p["patient_id"] not in completed]
    if not todo:
        print("Nothing to do — all patients already completed.")
        return

    # Shared state accessed from worker threads
    write_lock   = threading.Lock()   # serialises all file writes
    counter_lock = threading.Lock()   # serialises success/error counters
    rate_lock    = threading.Lock()   # enforces global request rate
    last_request_time = [0.0]         # mutable cell shared across threads

    rpm        = rat_cfg.get("rate_limit_rpm", 3500)
    min_gap    = 60.0 / rpm           # minimum seconds between any two requests
    n_workers  = args.workers
    mode       = "a"                  # always append — completed set handles dedup

    counters = {"success": 0, "errors": 0}

    # One OpenAI client per thread (the SDK is not thread-safe for a single client)
    _thread_local = threading.local()

    def get_client():
        if not hasattr(_thread_local, "client"):
            _thread_local.client = OpenAI(api_key=api_key)
        return _thread_local.client

    def rate_wait():
        """Block until the global rate limit gap has elapsed, then stamp."""
        with rate_lock:
            now  = time.monotonic()
            wait = last_request_time[0] + min_gap - now
            if wait > 0:
                time.sleep(wait)
            last_request_time[0] = time.monotonic()

    def call_api(instr, user, kwargs):
        """Make one API call with half-budget retry on context overflow."""
        client = get_client()
        rate_wait()
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": instr},
                {"role": "user",   "content": user},
            ],
            temperature=rat_cfg["temperature"],
            max_tokens=max_output,
        )
        return resp, False   # (response, retried)

    def process(patient):
        pid  = patient["patient_id"]
        instr, user, bd = build_prompt(patient, **prompt_kwargs)
        tqdm.write(f"  pid={pid}  {format_breakdown(bd)}")

        # Save prompt before API call so it's always auditable
        with write_lock:
            pout.write(json.dumps({
                "patient_id": pid,
                "breakdown":  bd,
                "system":     instr,
                "user":       user,
            }) + "\n")
            pout.flush()

        try:
            try:
                resp, retried = call_api(instr, user, prompt_kwargs)
            except _openai.BadRequestError:
                tqdm.write(f"  ⚠ Context too long pid={pid}: retrying at half budget")
                half_kwargs = {**prompt_kwargs,
                               "notes_tokens_per_visit": prompt_kwargs["notes_tokens_per_visit"] // 2,
                               "docs_tokens_total":      prompt_kwargs["docs_tokens_total"] // 2,
                               "max_input_tokens":       max_input_tokens // 2}
                instr2, user2, bd2 = build_prompt(patient, **half_kwargs)
                tqdm.write(f"         retry  {format_breakdown(bd2)}")
                rate_wait()
                client = get_client()
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": instr2},
                        {"role": "user",   "content": user2},
                    ],
                    temperature=rat_cfg["temperature"],
                    max_tokens=max_output,
                )
                retried = True

            record = {
                "patient_id": pid,
                "rationale":  resp.choices[0].message.content,
                "tokens_in":  resp.usage.prompt_tokens,
                "tokens_out": resp.usage.completion_tokens,
            }
            if retried:
                record["retried"] = True

            tqdm.write(f"         ✓ pid={pid}  "
                       f"in={resp.usage.prompt_tokens} out={resp.usage.completion_tokens}")

            with write_lock:
                fout.write(json.dumps(record) + "\n")
                fout.flush()

            with counter_lock:
                counters["success"] += 1

        except _openai.RateLimitError as e:
            wait = getattr(e, "retry_after", None) or 60
            tqdm.write(f"  ⚠ Rate limit pid={pid}: waiting {wait}s (will not retry)")
            time.sleep(wait)
            with counter_lock:
                counters["errors"] += 1

        except Exception as e:
            tqdm.write(f"  ✗ Error pid={pid}: {str(e)[:120]}")
            with counter_lock:
                counters["errors"] += 1

    print(f"Workers: {n_workers}  Rate limit: {rpm} rpm  "
          f"({rpm/n_workers:.0f} rpm per worker)")

    with open(output_path, mode) as fout, \
         open(prompts_path, mode) as pout, \
         ThreadPoolExecutor(max_workers=n_workers) as pool:

        futures = {pool.submit(process, p): p["patient_id"] for p in todo}
        for _ in tqdm(as_completed(futures), total=len(futures),
                      desc="Generating rationales"):
            pass   # progress tracked by tqdm; errors printed inline by process()

    print(f"\nDone — success={counters['success']}  errors={counters['errors']}")
    print(f"Rationales → {output_path}")
    print(f"Prompts    → {prompts_path}")


if __name__ == "__main__":
    main()