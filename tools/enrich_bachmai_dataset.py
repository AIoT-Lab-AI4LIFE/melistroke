#!/usr/bin/env python3
"""Run only unresolved evidence-backed tasks against the user's local Qwen.

This does not modify the rules-only report. Completed task files are reused.
Bounded thinking and direct-JSON fallback retain full evidence and failed attempts;
responses are never repaired or replaced with synthetic clinical conclusions.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bachmai_analysis.v2.enrichment import run_tasks,run_resilient_tasks,settings,select_failed_tasks,read_cache,cache_lock,audit_completion_coverage,validate_claim


def select_sample(tasks,n,seed):
    """Cover delivery and requested-field strata before seeded random remainder."""
    rng=random.Random(seed);tasks=list(tasks);rng.shuffle(tasks)
    selected={}
    for batch in ("BN1","BN2","BN3","BN4"):
        for t in tasks:
            if t["batch"]==batch:selected[t["task_id"]]=t;break
    for field in sorted({v for t in tasks for v in t["requested_variables"]}):
        for t in tasks:
            if field in t["requested_variables"] and len(selected)<n:selected[t["task_id"]]=t;break
    for t in tasks:
        if len(selected)>=n:break
        selected[t["task_id"]]=t
    return list(selected.values())[:n]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,default=ROOT/"results/bachmai_dataset_paper_rules/restricted/llm_tasks.jsonl")
    parser.add_argument("--cache-dir",type=Path,default=ROOT/"results/bachmai_selective_llm_cache")
    parser.add_argument("--serving-env",type=Path,default=Path("/home/azureuser/minhnion/Qwen-serving/.env"))
    parser.add_argument("--base-url",default="http://127.0.0.1:8010")
    parser.add_argument("--model",default="qwen3.5-35b-a3b")
    parser.add_argument("--concurrency",type=int,choices=[1,2],default=2)
    parser.add_argument("--limit",type=int,default=0,help="0 runs all tasks; positive values select a stratified reproducible sample")
    parser.add_argument("--seed",type=int,default=20261104)
    parser.add_argument("--max-tokens",type=int,default=12288)
    parser.add_argument("--max-context",type=int,default=32768)
    parser.add_argument("--tokenizer-path",type=Path,default=Path("/home/azureuser/minhnion/Qwen-serving/weights/Qwen3.5-35B-A3B-GPTQ-Int4/tokenizer.json"))
    parser.add_argument("--no-thinking",action="store_true")
    parser.add_argument("--thinking-budget",type=int,default=8192,help="Separate reasoning limit, reserving output tokens for JSON; 0 disables the explicit limit")
    parser.add_argument("--temperature",type=float,default=None)
    parser.add_argument("--presence-penalty",type=float,default=1.5)
    parser.add_argument("--no-recovery",action="store_true",help="Disable bounded direct-JSON fallback for a controlled single-configuration experiment")
    parser.add_argument("--retry-failed",action="store_true",help="Explicitly rerun failed requests; complete outputs remain cached")
    parser.add_argument("--failed-only",action="store_true",help="With --retry-failed, select only matching failed tasks with no complete result, including when changing the token budget")
    parser.add_argument("--status",action="store_true",help="Show unique task completion across all cached attempts, without contacting serving")
    parser.add_argument("--dry-run",action="store_true",help="List scope without reading credentials or contacting serving")
    args=parser.parse_args()
    tasks=[json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.limit<0:parser.error("--limit must be nonnegative")
    if not 256<=args.max_tokens<args.max_context:parser.error("--max-tokens must be at least 256 and below --max-context")
    if args.thinking_budget<0 or (not args.no_thinking and args.thinking_budget>=args.max_tokens):parser.error("--thinking-budget must be nonnegative and smaller than --max-tokens")
    if args.status:
        try:
            complete,errors=read_cache(args.cache_dir,tasks)
            failed=select_failed_tasks(tasks,args.cache_dir)
            coverage_issues=audit_completion_coverage(args.cache_dir,tasks)
        except ValueError as exc:parser.error(str(exc))
        print(json.dumps({'requested_tasks':len(tasks),'complete':len(complete)-len(coverage_issues),'failed':len(failed)+len(coverage_issues),
                          'pending':len(tasks)-len(complete)-len(failed),'cache_errors':errors,
                          'completion_coverage_issues':coverage_issues,
                          'rejected_claims':sum(not c['valid'] or not validate_claim(c['claim'],t)[0] for t in tasks if (r:=complete.get(t['task_id'])) for c in r.get('validated_claims',[])),
                          'clinical_adjudication':False},indent=2));return
    if args.failed_only and not args.retry_failed:parser.error("--failed-only requires --retry-failed")
    if not args.dry_run:
        try:
            with cache_lock(args.cache_dir):issues=audit_completion_coverage(args.cache_dir,tasks,mark_incomplete=True)
        except ValueError as exc:parser.error(str(exc))
        if issues:print(f"Coverage audit: {len(issues):,} responses omitted requested variables; original replies archived for regeneration",flush=True)
    if args.failed_only:
        original_n=len(tasks)
        try:tasks=select_failed_tasks(tasks,args.cache_dir)
        except ValueError as exc:parser.error(str(exc))
        print(f"Recovery scope: {len(tasks):,} failed tasks out of {original_n:,}; all complete results are protected",flush=True)
    if args.limit:tasks=select_sample(tasks,args.limit,args.seed)
    print(f"Selected {len(tasks):,} tasks; no resolved rule fields will be overwritten",flush=True)
    if args.dry_run:
        print(json.dumps({"tasks":len(tasks),"requested_fields":sorted({k for t in tasks for k in t['requested_variables']}),"cache_dir":str(args.cache_dir)},indent=2));return
    if not tasks:
        print("No selected tasks remain; no serving request performed",flush=True);return
    complete,errors=read_cache(args.cache_dir,tasks)
    if errors:parser.error("Cache contains unreadable or mismatched outputs; inspect before recovery")
    if len(complete)==len(tasks):
        print("All selected tasks have complete cached results; no serving request performed",flush=True);return
    config=settings(args.model,not args.no_thinking,args.max_tokens,
                    thinking_token_budget=args.thinking_budget if not args.no_thinking and args.thinking_budget else None,
                    temperature=args.temperature if args.temperature is not None else (0.7 if args.no_thinking else 1.0),
                    top_p=0.8 if args.no_thinking else 0.95,presence_penalty=args.presence_penalty,completion_contract="all_requested_v1")
    key=os.environ.get("BACHMAI_QWEN_API_KEY")
    if not key and args.serving_env.exists():
        for line in args.serving_env.read_text().splitlines():
            if line.startswith("GENERATION_API_KEY="):key=line.split("=",1)[1].strip().strip("\"'");break
    if not key:parser.error("Set BACHMAI_QWEN_API_KEY or provide the local serving .env")
    if not args.tokenizer_path.is_file():parser.error("Local tokenizer is required for context preflight; provide --tokenizer-path")
    runner=run_tasks if args.no_recovery else run_resilient_tasks
    try:
        with cache_lock(args.cache_dir):
            result=asyncio.run(runner(tasks,args.cache_dir,api_key=key,base_url=args.base_url,config=config,concurrency=args.concurrency,retry_failed=args.retry_failed,tokenizer_path=args.tokenizer_path,max_context=args.max_context))
    except ValueError as exc:parser.error(str(exc))
    complete,errors=read_cache(args.cache_dir,tasks)
    remaining=len(tasks)-len(complete)
    print(f"Selected scope: {len(complete):,}/{len(tasks):,} complete; {remaining:,} unresolved; no output repair",flush=True)
    if remaining or errors:raise SystemExit(1)


if __name__=="__main__":main()
