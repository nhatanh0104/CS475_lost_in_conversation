"""
Scheduled conversations: shards are sent verbatim on a fixed schedule (no LLM user, no per-turn classifier).
Only generates and logs the conversation; scoring is offline (score_schedules.py), so is_correct/score are None.
"""
import threading

from model_openai import generate
from schedules import PROTOCOL, build_schedule, canonical_condition, draw_order, render_turns
from tasks import get_task
from utils import date_str, extract_conversation
from utils_log import log_conversation

MAX_TOKENS = 1000    # same as the baseline simulators
TEMPERATURE = 1.0
MAX_EMPTY_RETRIES = 3

_log_lock = threading.Lock()


class ConversationSimulatorScheduled:
    def __init__(self, sample, assistant_model, condition, run_idx, deps, deps_sha=None, dataset_fn=None, log_folder="logs_sched"):
        self.sample = sample
        self.task = get_task(sample["task"])
        self.assistant_model = assistant_model
        self.n = len(sample["shards"])
        self.condition = canonical_condition(condition, self.n)
        self.run_idx = run_idx
        self.deps_sha = deps_sha
        self.dataset_fn = dataset_fn
        self.log_folder = log_folder
        self.schedule = build_schedule(self.n, self.condition)

        ids = [s["shard_id"] for s in sample["shards"]]
        if self.condition in ("full", "concat"):  # the task's own single-turn prompts, original order
            self.order = ids
            prompt = self.task.populate_fully_specific_prompt(sample) if self.condition == "full" else self.task.populate_concat_prompt(sample)
            self.turns = [(prompt, ids)]
        else:
            self.order = draw_order(sample, run_idx, deps)
            self.turns = render_turns(sample, run_idx, self.order, self.schedule)

    def run(self, verbose=False, save_log=True):
        trace = [{"role": "system", "content": self.task.generate_system_prompt(self.sample), "timestamp": date_str()}]
        for text, shard_ids in self.turns:
            trace.append({"role": "user", "content": text, "timestamp": date_str()})
            for sid in shard_ids:
                trace.append({"role": "log", "content": {"type": "shard_revealed", "shard_id": sid}, "timestamp": date_str()})

            for attempt in range(MAX_EMPTY_RETRIES + 1):
                obj = generate(extract_conversation(trace, to_str=False), model=self.assistant_model, temperature=TEMPERATURE, return_metadata=True, max_tokens=MAX_TOKENS)
                if obj["message"] and obj["message"].strip():
                    break
                # Bedrock rejects empty assistant messages in the history; resample this turn and leave a record
                trace.append({"role": "log", "content": {"type": "empty-reply", "attempt": attempt}, "timestamp": date_str()})
            else:
                raise RuntimeError(f"empty reply {MAX_EMPTY_RETRIES + 1} times from {self.assistant_model}")

            trace.append({"role": "assistant", "content": obj["message"], "timestamp": date_str(), "cost_usd": obj["total_usd"],
                          "prompt_tokens": obj["prompt_tokens"], "completion_tokens": obj["completion_tokens"],
                          "truncated": obj["completion_tokens"] >= MAX_TOKENS})
            if verbose:
                print(f"\033[92m[user] {text}\033[0m\n\033[91m[assistant] {obj['message']}\033[0m")

        if save_log:
            info = {"protocol": PROTOCOL, "condition": self.condition, "run_idx": self.run_idx, "n_shards": self.n, "T": len(self.schedule),
                    "order": self.order, "schedule": [ids for _, ids in self.turns], "deps_sha": self.deps_sha}
            with _log_lock:
                log_conversation(f"sched-{self.condition}", self.task.get_task_name(), self.sample["task_id"], self.dataset_fn, self.assistant_model,
                                 system_model="NA", user_model="NA", trace=trace, additional_info=info, log_folder=self.log_folder)
        return trace
