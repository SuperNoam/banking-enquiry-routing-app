"""Run a fresh, bounded model conversation and retain its tool evidence."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import uuid4

from banking77.common import ROOT, digest
from banking77.analysis.llm_client import LLMError
from banking77.analysis.tools import AnalysisTools

MAX_MODEL_REPLIES = 16
MAX_TOOL_REQUESTS = 12
MAX_CORRECTIONS = 2
QUESTION_LIMIT = 4000
PROMPT_PATH = "prompts/analysis_agent.txt"
RUNTIME_TRACES = ROOT / "results/runtime_traces.jsonl"
_trace_lock = Lock()


def json_text(value):
    # ASCII also permits logging an invalid Unicode escape returned by a provider.
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def error_result(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def append_trace(path, trace):
    line = json_text(trace) + "\n"
    with _trace_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)


def _decode_arguments(raw):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    try:
        value = json.loads(raw, parse_constant=reject_constant)
        if isinstance(value, dict):
            json_text(value)
            return value
    except (ValueError, TypeError, RecursionError):
        pass
    return None


def _call_entry(call):
    function = call.get("function") if isinstance(call, dict) else None
    function = function if isinstance(function, dict) else {}
    return {
        "call_id": call.get("id") if isinstance(call, dict) else None,
        "name": function.get("name"),
        "raw_arguments": function.get("arguments"),
        "arguments": _decode_arguments(function.get("arguments")),
        "dispatched": False,
    }


def _evidence(calls):
    source_ids, run_ids = set(), set()
    for call in calls:
        result = call["result"]
        if not result["ok"]:
            continue
        data = result["data"]
        run_ids.update(data.get("run_ids", []))
        if data.get("run_id"):
            run_ids.add(data["run_id"])
        for row in data.get("examples", []) + data.get("representatives", []):
            source_ids.add(row["source_id"])
    return {"source_ids": sorted(source_ids), "run_ids": sorted(run_ids)}


def unsupported_source_ids(answer, evidence):
    """Source IDs the answer cites that no successful tool call returned, such as invented examples."""
    cited = set(re.findall(r"\btrain_\d+\b", answer or ""))
    return sorted(cited - set(evidence["source_ids"]))


class AnalysisAgent:
    def __init__(self, client, tools=None):
        self.client = client
        self.tools = tools if tools is not None else AnalysisTools()
        self.prompt = (self.tools.root / PROMPT_PATH).read_text(encoding="utf-8")
        self.prompt_sha256 = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def answer(self, question, *, trace_path=RUNTIME_TRACES):
        if not isinstance(question, str) or not question.strip() or len(question) > QUESTION_LIMIT:
            raise ValueError(f"Enter an analysis question of up to {QUESTION_LIMIT:,} characters.")
        started = perf_counter()
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "system", "content": "Project settings: " + json_text(self.tools.settings)},
            {"role": "user", "content": question},
        ]
        if trace_path is not None:
            # Check storage before a paid request so a normal submission can retain its evidence.
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8"):
                pass
        trace = {
            "execution_id": uuid4().hex,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "model_requested": self.client.model,
            "prompt_sha256": self.prompt_sha256,
            "settings": self.tools.settings,
            "configuration_sha256": digest(self.tools.root / "config/config.json"),
            "model_replies": [], "calls": [], "answer": None, "error": None,
            "tool_requests": 0, "corrections": 0,
        }
        self._run(messages, trace)
        trace["status"] = "failed" if trace["error"] else "answered"
        trace["evidence"] = _evidence(trace["calls"])
        trace["unsupported_source_ids"] = unsupported_source_ids(trace["answer"], trace["evidence"])
        trace["duration_seconds"] = round(perf_counter() - started, 3)
        trace["usage"] = {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [(entry["usage"] or {}).get(field) for entry in trace["model_replies"]]
            trace["usage"][field] = sum(values) if values and all(type(value) is int for value in values) else None
        trace["history"] = messages
        if trace_path is not None:
            try:
                append_trace(trace_path, trace)
            except OSError:
                trace["trace_save_error"] = "The trace could not be written. Download it from the app to keep a copy."
        return trace

    def _run(self, messages, trace):
        needs_correction = False
        seen_ids = set()
        for _ in range(MAX_MODEL_REPLIES):
            try:
                reply = self.client.complete(messages, self.tools.definitions)
            except LLMError as error:
                trace["error"] = error_result(error.code, str(error))["error"]
                return

            message = reply.message
            trace["model_replies"].append({"model": reply.model, "finish_reason": reply.finish_reason,
                                           "message": message, "usage": reply.usage})
            if not isinstance(message, dict) or message.get("role") != "assistant":
                trace["error"] = error_result("MALFORMED_REPLY", "Expected an assistant reply.")["error"]
                return
            messages.append(message)
            calls = message.get("tool_calls")
            if calls is None or calls == []:
                content = message.get("content") or message.get("refusal")
                if reply.finish_reason == "stop" and isinstance(content, str) and content.strip():
                    trace["answer"] = content.strip()
                else:
                    trace["error"] = error_result("INCOMPLETE_REPLY", "The API reply ended without a complete answer.")["error"]
                return

            entries = [_call_entry(call) for call in calls] if isinstance(calls, list) else [_call_entry(calls)]
            trace["calls"].extend(entries)
            entry = entries[0]
            call_id, name = entry["call_id"], entry["name"]
            if (not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict)
                    or calls[0].get("type") != "function" or reply.finish_reason != "tool_calls"
                    or not isinstance(call_id, str) or not call_id or call_id in seen_ids
                    or not isinstance(name, str) or not name
                    or not isinstance(entry["raw_arguments"], str)):
                outcome = error_result("MALFORMED_REPLY", "Expected one function request with a unique call ID and JSON arguments.")
                for item in entries:
                    item["result"] = outcome
                trace["tool_requests"] += min(len(entries), MAX_TOOL_REQUESTS - trace["tool_requests"])
                trace["error"] = outcome["error"]
                return
            seen_ids.add(call_id)
            if trace["tool_requests"] == MAX_TOOL_REQUESTS:
                outcome = error_result("TOOL_LIMIT", f"The agent reached its {MAX_TOOL_REQUESTS}-request limit.")
            elif needs_correction and trace["corrections"] == MAX_CORRECTIONS:
                outcome = error_result("CORRECTION_LIMIT", f"The agent reached its {MAX_CORRECTIONS}-correction limit.")
            else:
                trace["tool_requests"] += 1
                trace["corrections"] += int(needs_correction)
                if entry["arguments"] is None:
                    outcome = error_result("INVALID_ARGUMENTS", "Send tool arguments as a valid JSON object.")
                else:
                    entry["dispatched"] = True
                    outcome = self.tools.invoke(name, entry["arguments"])
            entry["result"] = outcome
            messages.append({"role": "tool", "tool_call_id": call_id, "content": json_text(outcome)})
            needs_correction = not outcome["ok"]
            if needs_correction and outcome["error"]["code"] in {"TOOL_LIMIT", "CORRECTION_LIMIT"}:
                trace["error"] = outcome["error"]
                return

        trace["error"] = error_result("REPLY_LIMIT", f"The agent reached its {MAX_MODEL_REPLIES}-reply limit.")["error"]
