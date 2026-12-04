"""
Information schedules: which shards are revealed in which user turn.

Pure functions, no LLM calls. Generalises the 4-turn pacing idea of feature/pacing-simulator (Nahed Zinout)
from problems with exactly 6 shards to any n >= 5.

Notation: n = number of shards, T = number of user turns, b = the turn that carries the 3-shard burst.
A schedule is a list of T turns; each turn is a list of positions (0-based) into the run's shard order.
An empty turn is a filler turn (a user message that reveals nothing).
"""
import hashlib
import json
import random

PROTOCOL = "sched-v1"
BURST = 3
MIN_SHARDS = 5  # fewer shards leave no room for a distinct middle burst

# Reveal nothing, accept no answer. The same two texts are used for both padded conditions of a run.
FILLERS = ["one sec", "hold on a moment", "just a moment please", "give me a second", "wait a minute"]

SINGLE_TURN = ("all", "full", "concat")


def _rng(*parts):
    return random.Random(int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big"))


# ---------- conditions ----------

def burst_turns(n):
    """Number of turns of the burst schedules (and number of burst positions)."""
    return n - (BURST - 1)


def canonical_condition(condition, n):
    """early / middle / late are names for burst positions; they map to the same b<k> so logs never duplicate."""
    T = burst_turns(n)
    return {"early": "b1", "middle": f"b{(T + 1) // 2}", "late": f"b{T}"}.get(condition, condition)


def conditions_for(n, task, tiers):
    """Canonical conditions of the given tiers for a problem with n shards, without duplicates, in tier order."""
    core = [canonical_condition(c, n) for c in ("early", "middle", "late")]
    tier = {
        1: core + ["maximal", "all"] + (["full", "concat"] if task != "math" else []),  # math FULL/CONCAT: logs_baseline
        2: ["early-pad", "late-pad"],
        3: [c for c in (f"b{k}" for k in range(1, burst_turns(n) + 1)) if c not in core],
    }
    return [c for t in tiers for c in tier[t]]


def build_schedule(n, condition):
    """List of turns; each turn is a list of positions 0..n-1 into the shard order ([] = filler turn)."""
    if n < MIN_SHARDS:
        raise ValueError(f"need at least {MIN_SHARDS} shards, got {n}")
    condition = canonical_condition(condition, n)
    if condition in SINGLE_TURN:
        return [list(range(n))]
    if condition == "maximal":
        return [[i] for i in range(n)]
    if condition == "early-pad":
        return [list(range(BURST))] + [[] for _ in range(BURST - 1)] + [[i] for i in range(BURST, n)]
    if condition == "late-pad":
        return [[i] for i in range(n - BURST)] + [[] for _ in range(BURST - 1)] + [list(range(n - BURST, n))]
    if condition[:1] == "b" and condition[1:].isdigit():
        b, T = int(condition[1:]), burst_turns(n)
        if not 1 <= b <= T:
            raise ValueError(f"burst position {b} outside 1..{T} for n={n}")
        return [[i] for i in range(b - 1)] + [list(range(b - 1, b - 1 + BURST))] + [[i] for i in range(b - 1 + BURST, n)]
    raise ValueError(f"unknown condition: {condition}")


# ---------- shard order ----------

def load_deps(path):
    """
    File: {task_id: {"deps": [[after, before], ...], "verified": bool, ...}}.
    Returns ({task_id: [(after, before), ...]}, short file hash, task_ids whose pairs nobody has hand-checked).
    """
    with open(path, "rb") as f:
        raw = f.read()
    data = json.loads(raw)
    unverified = [t for t, v in data.items() if not v.get("verified")]
    return {t: [tuple(p) for p in v["deps"]] for t, v in data.items()}, hashlib.sha256(raw).hexdigest()[:12], unverified


def respects(order, deps):
    pos = {s: i for i, s in enumerate(order)}
    return all(pos[before] < pos[after] for after, before in deps)


def draw_order(sample, run_idx, deps):
    """
    One random shard order per (problem, run), shared by every condition. Shard 1 (the intent) stays first; `deps`
    pairs (after, before) are respected. Uniform over the valid orders (rejection sampling); if valid orders are too
    rare to hit, falls back to a random topological sort.
    """
    ids = [s["shard_id"] for s in sample["shards"]]
    first, rest = ids[0], ids[1:]
    for after, before in deps:
        if after not in ids or before not in ids or after == before or after == first:
            raise ValueError(f"{sample['task_id']}: bad dependency ({after} after {before})")
    deps = [(a, b) for a, b in deps if b != first]  # shard 1 always comes first anyway
    rng = _rng(sample["task_id"], run_idx, "order")
    for _ in range(5000):
        cand = rest[:]
        rng.shuffle(cand)
        if respects(cand, deps):
            return [first] + cand
    out, left = [], rest[:]
    while left:
        free = [s for s in left if not any(a == s and b in left for a, b in deps)]
        if not free:
            raise ValueError(f"{sample['task_id']}: cyclic dependencies {deps}")
        out.append(rng.choice(free))
        left.remove(out[-1])
    return [first] + out


# ---------- text ----------

def filler_texts(task_id, run_idx, k):
    return _rng(task_id, run_idx, "filler").sample(FILLERS, k)


def render_turns(sample, run_idx, order, schedule):
    """User messages: shards verbatim, joined by newlines, no headers. Returns [(text, [shard_id, ...]), ...]."""
    text = {s["shard_id"]: s["shard"] for s in sample["shards"]}
    fillers = iter(filler_texts(sample["task_id"], run_idx, sum(1 for t in schedule if not t)))
    turns = []
    for positions in schedule:
        ids = [order[p] for p in positions]
        turns.append(("\n".join(text[i] for i in ids) if ids else next(fillers), ids))
    return turns
