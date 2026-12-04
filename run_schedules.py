"""
Driver for the schedule experiment. Resumes by the run_idx values that are missing (not by count), because runs are
paired across conditions through (task_id, run_idx).

  python run_schedules.py --tasks math code --models bedrock/us-east-1/us.meta.llama3-1-8b-instruct-v1:0 --tiers 1 2 --N_runs 10 --N_workers 6
"""
import argparse
import json
import os
import random
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import git
import tqdm

from schedules import MIN_SHARDS, PROTOCOL, canonical_condition, conditions_for, load_deps
from simulator_scheduled import ConversationSimulatorScheduled
from utils_log import get_log_files


def done_runs(condition, task, model, dataset_fn, log_folder):
    """(task_id, run_idx) -> number of records. Refuses to resume on top of another protocol version."""
    done = Counter()
    for fn in get_log_files(f"sched-{condition}", task, model, force_create=False, log_folder=log_folder):
        with open(fn) as f:
            for i, line in enumerate(f, 1):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    raise SystemExit(f"{fn}:{i} is not valid JSON (a write was interrupted?). Remove that line, then rerun; the run_idx will be regenerated.")
                if d["assistant_model"] != model or d["dataset_fn"] != dataset_fn.split("/")[-1]:
                    continue
                if d["protocol"] != PROTOCOL:
                    raise SystemExit(f"{fn} holds protocol {d['protocol']}, code is {PROTOCOL}: use a new --log_folder")
                done[(d["task_id"], d["run_idx"])] += 1
    return done


def build_todos(samples, args, tier):
    todos, cache = [], {}
    for model in args.models:
        for s in samples:
            n = len(s["shards"])
            if args.conditions:
                conds = list(dict.fromkeys(canonical_condition(c, n) for c in args.conditions))
            else:
                conds = conditions_for(n, s["task"], [tier])
            for c in conds:
                key = (c, s["task"], model)
                if key not in cache:
                    cache[key] = done_runs(c, s["task"], model, args.dataset_file, args.log_folder)
                todos += [(s, model, c, r) for r in range(args.run_start, args.run_start + args.N_runs) if cache[key][(s["task_id"], r)] == 0]
    dups = sum(v - 1 for d in cache.values() for v in d.values() if v > 1)
    return todos, dups


def run_one(todo, args, deps, deps_sha):
    s, model, cond, r = todo
    try:
        ConversationSimulatorScheduled(s, model, cond, r, deps.get(s["task_id"], []), deps_sha, args.dataset_file, args.log_folder).run(verbose=args.verbose)
        return True
    except Exception:
        tqdm.tqdm.write(f"\033[91m[Error on {s['task_id']}; {model}; {cond}; run {r}]:\n{traceback.format_exc()}\033[0m")
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_file", default="data/sharded_instructions_600.json")
    ap.add_argument("--deps_file", default="data/shard_deps.json")
    ap.add_argument("--tasks", nargs="+", default=["math", "code"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tiers", nargs="+", type=int, default=[1, 2], choices=[1, 2, 3])
    ap.add_argument("--conditions", nargs="+", default=None, help="explicit conditions; overrides --tiers")
    ap.add_argument("--N_runs", type=int, default=10)
    ap.add_argument("--run_start", type=int, default=0, help="first run_idx (10 for the pre-committed extension to N=20)")
    ap.add_argument("--N_workers", type=int, default=6)
    ap.add_argument("--passes", type=int, default=2, help="repeat to fill conversations that failed on API errors")
    ap.add_argument("--limit", type=int, default=None, help="pilot: only this many problems per task (fixed random subset)")
    ap.add_argument("--log_folder", default="logs_sched")
    ap.add_argument("--dry_run", action="store_true", help="print the counts and stop")
    ap.add_argument("--allow_dirty", action="store_true", help="run with uncommitted changes (pilots and tests only)")
    ap.add_argument("--allow_missing_deps", action="store_true", help="run without dependency tags (tests only)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.allow_dirty and git.Repo(search_parent_directories=True).is_dirty(untracked_files=True):
        raise SystemExit("Uncommitted changes: the logged git hash would not identify the code. Commit, or pass --allow_dirty for a pilot.")

    if not args.dry_run and any(m.startswith("bedrock/") for m in args.models) and not os.environ.get("BEDROCK_PROFILE"):
        raise SystemExit("BEDROCK_PROFILE is not set: boto3 would silently use (and bill) the default AWS profile.")

    with open(args.dataset_file) as f:
        samples = [d for d in json.load(f) if d["task"] in args.tasks and len(d["shards"]) >= MIN_SHARDS]
    if args.limit:
        picked = []
        for task in args.tasks:
            pool = sorted((d for d in samples if d["task"] == task), key=lambda d: d["task_id"])
            picked += random.Random(0).sample(pool, min(args.limit, len(pool)))
        samples = picked

    if args.allow_missing_deps:
        deps, deps_sha = {}, None
    else:
        deps, deps_sha, unverified = load_deps(args.deps_file)
        missing = [s["task_id"] for s in samples if s["task_id"] not in deps]
        if missing:
            raise SystemExit(f"{len(missing)} problems have no dependency entry in {args.deps_file}, e.g. {missing[:3]}")
        todo_check = sorted({s["task_id"] for s in samples} & set(unverified))
        if todo_check and not args.dry_run and not args.allow_dirty:
            raise SystemExit(f"{len(todo_check)} problems have dependency tags nobody has hand-checked, e.g. {todo_check[:3]}. Check them, or pass --allow_dirty for a pilot.")

    print(f"{len(samples)} problems: {dict(Counter(s['task'] for s in samples))}; protocol {PROTOCOL}; deps {deps_sha}")
    failed = 0
    for tier in ([None] if args.conditions else args.tiers):
        for p in range(args.passes):
            todos, dups = build_todos(samples, args, tier)
            random.Random(p).shuffle(todos)  # mix conditions so drift over time does not line up with a condition
            print(f"[tier {tier or 'explicit'}, pass {p + 1}] {len(todos)} conversations to run; duplicates in logs: {dups}")
            print("   ", dict(Counter(c for _, _, c, _ in todos)))
            if args.dry_run or not todos:
                break
            with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
                ok = list(tqdm.tqdm(ex.map(lambda t: run_one(t, args, deps, deps_sha), todos), total=len(todos)))
            print(f"    failed: {ok.count(False)}")
        failed += len(build_todos(samples, args, tier)[0])
    print(f"still missing: {failed}")
    return failed


if __name__ == "__main__":
    main()
