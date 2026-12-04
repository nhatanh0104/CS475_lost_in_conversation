"""
Offline scoring: grade the FINAL assistant reply of every logged conversation. Never edits the logs; writes a sidecar
<log_folder>_scored/<same path>.jsonl with one record per conv_id. Resumes by conv_id.

  math:  python score_schedules.py --tasks math --extractor gemma4:26b --log_folder logs_sched      (needs the extractor model)
  code:  run inside the sandbox wrapper (executes model-written code): no network, home folder hidden.

Every reply that was generated gets a score. A reply that cannot be extracted or evaluated scores 0 and keeps the reason
in `status`. Only an unreachable extractor leaves a conversation unscored (the run stops; rerun it to continue).
"""
import argparse
import glob
import json
import multiprocessing
import os
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import tqdm

SCORER = "score-v1"
MAX_WALL = 120      # seconds per program, on top of the repo's 6 s per test
MAX_MEM = 3 << 30   # address space per program
MAX_LLM_TRIES = 3


class ExtractorDown(Exception):
    pass


# ---------- code ----------

_last = {}  # outcome of the most recent program run in this worker process


def _child(conn, sample, generation, tests, timeout):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEM, MAX_MEM))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    from tasks.code.eval_code import run_test
    try:
        results, meta = run_test(sample, tests, test=generation, timeout=timeout)
    except BaseException as e:
        results, meta = [-4], {"error_message": f"Error during testing: {e!r}"}
    conn.send(([r if r is True or type(r) is int else False for r in results], str(meta.get("error_message", ""))[:300]))


def safe_check_correctness(sample, generation, tests, timeout, debug=False):
    """Drop-in for eval_code.check_correctness that cannot crash on a killed program and limits memory and wall time."""
    n = len(json.loads(tests)["inputs"])
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(child, sample, generation, tests, timeout))
    p.start()
    child.close()
    try:
        if parent.poll(min((timeout + 1) * n + 5, MAX_WALL)):
            results, msg = parent.recv()
        else:
            results, msg = [-1] * max(n, 1), "global timeout"
    except (EOFError, OSError):
        results, msg = [-1] * max(n, 1), "program died"
    finally:
        p.kill()
        p.join()
        parent.close()
    _last.update(results=results, msg=msg)
    return results, {"error_message": msg}


def score_code(reply, sample):
    import tasks.code.task_code as tc
    tc.check_correctness = safe_check_correctness
    task, out = tc.TaskCode(), {"extracted": "", "score": 0, "detail": ""}
    try:
        out["extracted"] = task.extract_answer(reply)
    except Exception as e:
        return {**out, "status": "no_answer", "detail": f"extractor: {e!r}"}
    if "def " not in (out["extracted"] or ""):
        return {**out, "status": "no_answer"}
    _last.clear()
    try:
        ok = bool(task.evaluator_function(out["extracted"], sample)["is_correct"])
    except Exception as e:
        return {**out, "status": "evaluator_error", "detail": repr(e)[:300]}
    msg = _last.get("msg", "")
    if ok:
        return {**out, "score": 1, "status": "correct"}
    status = {"Wrong Answer": "wrong", "Time Limit Exceeded": "timeout", "global timeout": "timeout", "program died": "killed"}.get(msg, "runtime_error")
    return {**out, "status": status, "detail": msg}


# ---------- math ----------

def logged_answer(record):
    """The answer the original run extracted for its last scored reply (only for checking this scorer on old logs)."""
    for kind in ("final-answer-evaluation", "answer-evaluation"):
        for m in reversed(record["trace"]):
            if m["role"] == "log" and m["content"]["type"] == kind:
                return m["content"]["exact_answer"]
    return ""


_coerced = threading.local()


def _string_answers(generate_json):
    # extractors sometimes return {"answer": 42} instead of "42"; SystemAgent's `in` check would raise TypeError on it
    def wrapped(*a, **k):
        out = generate_json(*a, **k)
        ans = out["message"].get("answer") if isinstance(out["message"], dict) else None
        if isinstance(ans, (int, float)) and not isinstance(ans, bool):
            out["message"]["answer"] = str(ans)
            _coerced.flag = True
        return out
    return wrapped


def extract_math(record, sample, extractor):
    """Returns (answer, detail). detail != "" means extraction failed although the extractor is up."""
    if extractor == "logged":
        return logged_answer(record), ""
    import system_agent
    from model_openai import generate, generate_json
    if not getattr(system_agent.generate_json, "_strings", False):
        system_agent.generate_json = _string_answers(generate_json)
        system_agent.generate_json._strings = True
    last = max(i for i, m in enumerate(record["trace"]) if m["role"] == "assistant")
    agent, err = system_agent.SystemAgent("math", extractor, sample), None
    for _ in range(MAX_LLM_TRIES):
        try:
            return agent.extract_answer(record["trace"][:last + 1]), ""
        except Exception as e:
            err = e
            if "Failed to get response" in str(e):  # API-level error: is the extractor down, or only this reply failing?
                try:
                    generate([{"role": "user", "content": "Say OK."}], model=extractor, temperature=0.0, max_tokens=5)
                except Exception as e2:
                    raise ExtractorDown(str(e2)[:200])
    return "", f"extractor: {err!r}"[:300]


def score_math(record, sample, extractor):
    from tasks import get_task
    _coerced.flag = False
    ans, detail = extract_math(record, sample, extractor)
    out = {"extracted": ans, "score": 0, "detail": detail, "coerced": _coerced.flag}
    if detail:
        return {**out, "status": "extractor_error"}
    try:
        ev = get_task("math").evaluator_function(ans, sample)
    except Exception as e:
        return {**out, "status": "evaluator_error", "detail": repr(e)[:300]}
    if "error" in ev:
        return {**out, "status": "no_answer", "detail": ev["error"][:300]}
    return {**out, "score": int(ev["score"] == 1.0), "status": "correct" if ev["score"] == 1.0 else "wrong"}


# ---------- driver ----------

def final_reply(record):
    return [m["content"] for m in record["trace"] if m["role"] == "assistant"][-1]


def score_one(record, sample, extractor):
    res = score_code(final_reply(record), sample) if record["task"] == "code" else score_math(record, sample, extractor)
    keep = {k: record.get(k) for k in ("conv_id", "task", "task_id", "conv_type", "condition", "run_idx", "assistant_model", "protocol")}
    return {**keep, "scorer": SCORER, "extractor": "task_specific" if record["task"] == "code" else extractor, **res}


def _score_code_job(args):
    return score_one(*args)


def read_jsonl(fn):
    out = []
    with open(fn) as f:
        for i, line in enumerate(f, 1):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"{fn}:{i} is not valid JSON; remove that line and rerun.")
    return out


def already_scored(fn, extractor):
    if not os.path.exists(fn):
        return set()
    done = read_jsonl(fn)
    other = {(d["scorer"], d["extractor"]) for d in done} - {(SCORER, extractor)}
    if other:
        raise SystemExit(f"{fn} was scored with {other}; never mix scorers or extractors. Use another --out_folder.")
    return {d["conv_id"] for d in done}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_folder", default="logs_sched")
    ap.add_argument("--out_folder", default=None)
    ap.add_argument("--dataset_file", default="data/sharded_instructions_600.json")
    ap.add_argument("--tasks", nargs="+", default=["math", "code"], choices=["math", "code"])
    ap.add_argument("--conv_types", nargs="+", default=None, help="default: all")
    ap.add_argument("--models", nargs="+", default=None, help="substring(s) of the assistant model name; default: all")
    ap.add_argument("--extractor", default="gemma4:26b", help="math answer extractor; 'logged' replays the answers stored in old logs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    out_folder = args.out_folder or args.log_folder.rstrip("/") + "_scored"

    if "code" in args.tasks and not os.environ.get("SCORE_SANDBOX"):
        raise SystemExit("Scoring code executes model-written programs. Run it through scripts/score_code.sh (sandboxed), or use --tasks math.")
    if "math" in args.tasks and args.extractor.startswith("bedrock/") and not os.environ.get("BEDROCK_PROFILE"):
        raise SystemExit("BEDROCK_PROFILE is not set: boto3 would silently use (and bill) the default AWS profile.")

    with open(args.dataset_file) as f:
        samples = {s["task_id"]: s for s in json.load(f)}
    totals, down = defaultdict(list), None
    for task in args.tasks:
        ext = "task_specific" if task == "code" else args.extractor
        for fn in sorted(glob.glob(f"{args.log_folder}/{task}/*/*.jsonl")):
            if args.conv_types and fn.split("/")[-2] not in args.conv_types:
                continue
            recs = [r for r in read_jsonl(fn) if not args.models or any(m in r["assistant_model"] for m in args.models)]
            out_fn = os.path.join(out_folder, os.path.relpath(fn, args.log_folder))
            done = already_scored(out_fn, ext)
            todo = [r for r in recs if r["conv_id"] not in done]
            if todo and not down:
                os.makedirs(os.path.dirname(out_fn), exist_ok=True)
                Pool = (lambda: ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork"))) if task == "code" else (lambda: ThreadPoolExecutor(args.workers))
                with open(out_fn, "a") as f, Pool() as ex:
                    futs = [ex.submit(_score_code_job, (r, samples[r["task_id"]], args.extractor)) for r in todo]
                    for fut in tqdm.tqdm(as_completed(futs), total=len(futs), desc=out_fn.split("/")[-1][:60]):
                        try:
                            f.write(json.dumps(fut.result()) + "\n")
                            f.flush()
                        except ExtractorDown as e:
                            down = down or e
                            for x in futs:
                                x.cancel()
                            break
            if os.path.exists(out_fn):
                ids = {r["conv_id"] for r in recs}
                for d in read_jsonl(out_fn):
                    if d["conv_id"] in ids:
                        totals[(task, d["assistant_model"].split("/")[-1], d["conv_type"])].append(d)
                totals[(task, "unscored", fn.split("/")[-2])] += [None] * (len(ids) - len(ids & already_scored(out_fn, ext)))
            else:
                totals[(task, "unscored", fn.split("/")[-2])] += [None] * len(recs)

    unscored = sum(len(v) for k, v in totals.items() if k[1] == "unscored")
    print("\n| task | model | conv_type | n | correct % | status counts |\n|---|---|---|---|---|---|")
    for (task, model, ct), v in sorted(totals.items()):
        if model != "unscored":
            print(f"| {task} | {model} | {ct} | {len(v)} | {100 * sum(d['score'] for d in v) / len(v):.1f} | {dict(Counter(d['status'] for d in v).most_common())} |")
    print(f"\nunscored: {unscored}")
    if down:
        raise SystemExit(f"STOPPED: the extractor is unreachable ({down}). Nothing was scored 0 because of it; fix it and rerun to continue.")
    return totals


if __name__ == "__main__":
    main()
