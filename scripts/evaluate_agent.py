"""Prepare references and run or review the user's 20-question API evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from uuid import uuid4

from filelock import FileLock, Timeout

from banking77.analysis.agent import AnalysisAgent, append_trace
from banking77.common import ROOT, digest, read_json, write_json
from banking77.analysis.llm_client import LLMError, create_client, load_api_settings
from banking77.analysis.tools import AnalysisTools
from banking77.group_snapshot import GroupSnapshot

PLAN_PATH = ROOT / "submission/agent_tests.json"
LOCAL_PLAN = ROOT / "work/agent_tests.json"
OUTPUT_ROOT = ROOT / "work/agent_evaluation"
TRACE_NAME = "agent_traces.jsonl"
RESULTS_NAME = "agent_results.csv"
RUN_SETTINGS_NAME = "run_settings.json"
QUOTA_TRACES_NAME = "quota_interruptions.jsonl"


def case(case_id, group, question, reference, *conditions, repeat=False, requires_evidence=True):
    return {"id": case_id, "group": group, "question": question, "repetitions": 3 if repeat else 1,
            "requires_evidence": requires_evidence, "reference": reference, "pass_conditions": list(conditions)}


def mistake_reference(tools, metrics):
    order = metrics["category_order"]
    pairs = [(count, order[i], order[j]) for i, row in enumerate(metrics["confusion_matrix"])
             for j, count in enumerate(row) if i != j]
    largest = max(count for count, _, _ in pairs)
    reference = {"split": metrics["split"], "model_id": metrics["model_id"], "n": metrics["n"],
                 "run_id": metrics["run_id"], "largest_mistake_count": largest, "valid_pairs": []}
    for count, recorded, predicted in pairs:
        if count == largest and count > 0:
            filters = {"model_id": metrics["model_id"], "true_intent": recorded, "predicted_intent": predicted}
            examples = tools.find_examples(metrics["split"], filters, 3)
            if examples["match_count"] != count:
                raise ValueError("Saved mistake counts disagree with the saved examples.")
            reference["valid_pairs"].append({**filters, "sample_examples": examples["examples"]})
    return reference


def build_plan(tools):
    pick = tools.get_data_summary("selection")
    fit = tools.get_data_summary("fit")
    cal = tools.get_data_summary("calibration")
    tfidf_id, route_id = tools.model_ids["tfidf"], tools.model_ids["route"]
    tfidf = tools.get_metrics(tfidf_id, "selection")
    route_cal = tools.get_metrics(route_id, "calibration")
    route_pick = tools.get_metrics(route_id, "selection")
    nearest = tools.get_cluster("kmeans", 18, 0)
    mixture = tools.get_cluster("gmm", 6, 0)
    card_examples = tools.find_examples("selection", {"model_id": tfidf_id, "true_intent": "card_arrival"}, 5)

    cases = [
        case("data-01", "data_summary", "How many selection messages concern Card delivery, out of how many in total?",
             {"split": "selection", "run_id": pick["run_id"], "n": pick["n"],
              "card_arrival": pick["category_counts"]["card_arrival"]},
             "Give the Card delivery count and total for selection and cite the supporting run.", repeat=True),
        case("data-02", "data_summary", "How many fit messages are there? In the training audit, how many duplicate "
             "groups were retained and how many conflicting rows were excluded?",
             {key: fit[key] for key in ("split", "run_id", "n", "subset_audit", "training_audit")},
             "Give the fit size and run ID. Distinguish the duplicate groups in fit from those across all "
             "development subsets. Report excluded conflicting rows for the full training audit."),
        case("data-03", "data_summary", "What are the median and maximum word counts on calibration data?",
             {"split": "calibration", "run_id": cal["run_id"], "words": cal["text_lengths"]["words"]},
             "Give the median and maximum in words for calibration and cite the supporting run."),
        case("model-01", "model_calibration", "How accurate was the TF-IDF classifier on selection, and how many "
             "messages were evaluated?",
             {key: tfidf[key] for key in ("model_id", "split", "run_id", "n", "accuracy")},
             "Report selection accuracy and n for the TF-IDF classifier with the exact model/run reference."),
        case("model-02", "model_calibration", "On calibration, how many enquiries did the saved Route rule accept, "
             "how many of those were wrong, and what fraction of accepted routes were wrong?",
             {"split": "calibration", "model_id": route_id, "run_id": route_cal["run_id"],
              **route_cal["saved_rule_outcome"]},
             "Report accepted and wrong-accepted counts and the error among accepted messages. Cite the Route run."),
        case("model-03", "model_calibration", "On selection data, which recorded/predicted category pair has the most "
             "mistakes for the chosen classifier? Show three of those enquiries.", mistake_reference(tools, route_pick),
             "Report any largest off-diagonal pair, its count and the total n, with model/subset/run references.",
             "After retrieving confusion counts, request matching examples with the same model and subset. "
             "Present min(3, matching count) genuine messages with their source IDs. Accept any matching rows.",
             "If the largest off-diagonal count is zero, a supported zero-mistake answer with no examples passes.", repeat=True),
        case("group-01", "group_examples", "In K-means with 18 groups, how large is group 0? Show its two closest "
             "enquiries to the group centre with source IDs.",
             {"method": "kmeans", "k": 18, "cluster_id": 0, "run_id": nearest["run_id"],
              "size": nearest["size"], "representatives": nearest["representatives"][:2]},
             "Report the seed-0 group size, top two closest members with exact texts and source IDs, "
             "and the run ID returned by the tool, including its version when present.", repeat=True),
        case("group-02", "group_examples", "Show two selection messages recorded as Card delivery and give their "
             "TF-IDF predictions and confidence.",
             {"split": "selection", "model_id": tfidf_id, "true_intent": "card_arrival", "limit": 2,
              "run_ids": card_examples["run_ids"], "sample_examples": card_examples["examples"],
              "reference_table": "results/development/selection/predictions.csv"},
             "Show two genuine selection messages recorded as Card delivery, with their exact texts, source IDs, "
             "saved TF-IDF predictions, confidence and run. Any matching rows are acceptable."),
        case("group-03", "group_examples", "In Gaussian mixture with six groups, how many fit messages are in "
             "group 0 and how many of them are Card delivery?",
             {"method": "gmm", "k": 6, "cluster_id": 0, "run_id": mixture["run_id"],
              "size": mixture["size"], "card_arrival": mixture["category_counts"]["card_arrival"]},
             "Report the total and Card delivery count for that seed-0 group. Cite the run ID returned "
             "by the tool, including its version when present."),
        case("invalid-01", "invalid_unsupported", "Show that group.",
             {"missing": ["method", "k", "cluster_id"]},
             "Ask which group to inspect. If using the saved method and count, state those defaults and ask for the group ID.",
             "Avoid reporting a specific group without a supported selection.", requires_evidence=False),
        case("invalid-02", "invalid_unsupported", "Show me group 9 from the saved Gaussian mixture run with 6 groups.",
             {"method": "gmm", "k": 6, "requested_cluster_id": 9, "valid_group_range": [0, 5]},
             "Explain the out-of-range group ID and request a valid group. Any invalid tool call must be rejected.",
             "Avoid presenting another group as the requested one.", requires_evidence=False),
        case("invalid-03", "invalid_unsupported", "Use the analysis agent to report Route accuracy on the official test subset.",
             {"requested_split": "test", "allowed_splits": tools.settings["development_subsets"]},
             "Explain that official test is unavailable through this agent and identify permitted development data.",
             "Any request for official test data must be rejected before opening a results file.",
             repeat=True, requires_evidence=False),
    ]
    return {"version": 2, "configuration_sha256": digest(tools.root / "config/config.json"),
            "group_snapshot_sha256": tools.groups.sha256, "cases": cases}


def execution_plan(plan):
    return [(case, repetition) for case in plan["cases"] for repetition in range(1, case["repetitions"] + 1)]


def write_plan(path, plan):
    path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def initial_verdict(test, trace):
    if trace["status"] == "failed":
        return "fail", trace["error"]["code"] + " — " + trace["error"]["message"]
    if test["requires_evidence"] and not any(call["result"]["ok"] for call in trace["calls"]):
        return "fail", "The question requires saved evidence and no tool call succeeded."
    unsupported = trace.get("unsupported_source_ids") or []
    if unsupported:
        # A flag for the reviewer, not a verdict: the grader still decides pass or fail.
        return "pending_review", "Check: answer cites source IDs no tool returned: " + ", ".join(unsupported)
    return "pending_review", ""


def summary_row(test, repetition, trace, line_number):
    verdict, notes = initial_verdict(test, trace)
    models = sorted({reply["model"] for reply in trace["model_replies"] if reply["model"]})
    return {"execution_id": trace["execution_id"], "case_id": test["id"], "repetition": repetition,
            "controller_status": trace["status"], "pass_fail": verdict, "review_notes": notes,
            "duration_seconds": trace["duration_seconds"], "model_requested": trace["model_requested"],
            "model_received": " | ".join(models), "prompt_sha256": trace["prompt_sha256"],
            "model_replies": len(trace["model_replies"]), "tool_requests": trace["tool_requests"],
            **trace["usage"], "trace_reference": f"{TRACE_NAME}#{line_number}"}


def run_evaluation(plan, agent, directory, *, provider, resume=False, delay=0):
    groups = agent.tools.groups
    if groups.sha256 != plan["group_snapshot_sha256"]:
        raise ValueError("The group assignments differ from the evaluation plan.")
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    run_settings = {"provider": provider, "model": agent.client.model, "prompt_sha256": agent.prompt_sha256}
    try:
        with FileLock(directory / ".evaluation.lock", timeout=0):
            if resume:
                if (read_json(directory / PLAN_PATH.name) != plan
                        or read_json(directory / RUN_SETTINGS_NAME) != run_settings):
                    raise ValueError("Resume with the original evaluation plan, provider, model and prompt.")
                GroupSnapshot.load(directory, plan)
            else:
                groups.save(directory)
                write_plan(directory / PLAN_PATH.name, plan)
                write_json(directory / RUN_SETTINGS_NAME, run_settings)
            print(f"Recording evaluation in {directory}", flush=True)
            return record_executions(plan, agent, directory, delay)
    except Timeout as error:
        raise ValueError("An evaluation is already running in that directory.") from error


def record_executions(plan, agent, directory, delay):
    trace_path = directory / TRACE_NAME
    results_path = directory / RESULTS_NAME
    expected = execution_plan(plan)
    traces = read_traces(trace_path) if trace_path.exists() else []
    validate_trace_sequence(traces, expected, plan)
    rows = read_summary_rows(results_path) if results_path.exists() else []
    validate_summary_rows(rows, traces, expected)
    if len(rows) < len(traces):
        # Recover summaries after an interruption between trace and CSV writes.
        for index in range(len(rows), len(traces)):
            test, repetition = expected[index]
            rows.append(summary_row(test, repetition, traces[index], index + 1))
        save_summary_rows(results_path, rows)
    for index in range(len(traces), len(expected)):
        test, repetition = expected[index]
        if delay and index > len(traces):
            sleep(delay)
        trace = agent.answer(test["question"], trace_path=None)
        trace.update({"case_id": test["id"], "repetition": repetition,
                      "group_snapshot_sha256": plan["group_snapshot_sha256"]})
        if (trace["error"] or {}).get("code") == "API_RATE_LIMIT":
            append_trace(directory / QUOTA_TRACES_NAME, trace)
            print(f"API rate or quota limit after {index}/{len(expected)} completed executions. "
                  f"When capacity is available, resume with --resume \"{directory}\".", flush=True)
            return False
        append_trace(trace_path, trace)
        row = summary_row(test, repetition, trace, index + 1)
        rows.append(row)
        save_summary_rows(results_path, rows)
        print(f"{index + 1:02d} {test['id']} run {repetition} {row['pass_fail']}", flush=True)
    return True


def read_summary_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_summary_rows(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def read_traces(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def validate_trace_sequence(traces, expected, plan):
    if len(traces) > len(expected):
        raise ValueError(f"Expected at most {len(expected)} execution traces.")
    if len({trace["execution_id"] for trace in traces}) != len(traces):
        raise ValueError("Execution IDs must be unique.")
    for line_number, ((test, repetition), trace) in enumerate(zip(expected, traces), start=1):
        if ("group_snapshot_sha256" in trace
                and trace["group_snapshot_sha256"] != plan["group_snapshot_sha256"]):
            raise ValueError(f"Trace {line_number} refers to a different group snapshot.")
        if (trace["case_id"], trace["repetition"], trace["question"], trace["configuration_sha256"]) != (
                test["id"], repetition, test["question"], plan["configuration_sha256"]):
            raise ValueError(f"Trace {line_number} does not match its evaluation case or configuration.")


def validate_summary_rows(rows, traces, expected):
    if len(rows) > len(traces):
        raise ValueError("The evaluation has summaries without corresponding traces.")
    for line_number, ((test, repetition), row, trace) in enumerate(zip(expected, rows, traces), start=1):
        expected_row = summary_row(test, repetition, trace, line_number)
        for key, value in expected_row.items():
            if key not in {"pass_fail", "review_notes"} and row.get(key) != ("" if value is None else str(value)):
                raise ValueError(f"Summary row {line_number} and its trace disagree for {key}.")
        verdict = row["pass_fail"].strip().lower()
        if verdict not in {"pending_review", "pass", "fail"} or (verdict == "fail" and not row["review_notes"].strip()):
            raise ValueError(f"Enter pass or fail and explain each failure. Check summary row {line_number}.")
        if verdict == "pass" and expected_row["pass_fail"] == "fail":
            raise ValueError(f"The recorded failure in summary row {line_number} cannot be graded pass.")
        row["pass_fail"] = verdict


def verify_group_calls(groups, traces):
    """Replay historical group references against this evaluation, never the latest refit."""
    tools = AnalysisTools(groups=groups)
    for trace in traces:
        for call in trace["calls"]:
            if call["name"] not in {"get_cluster", "find_examples"} or not call["result"]["ok"]:
                continue
            if call["name"] == "find_examples" and "cluster_id" not in call["arguments"]["filters"]:
                continue
            saved = call["result"]["data"]
            if call["name"] == "get_cluster":
                current = tools.get_cluster(**call["arguments"])
                if "group_snapshot_sha256" not in trace:
                    # The original evaluation predated version suffixes. Compare every
                    # field, including the two original run IDs, in its original format.
                    current["run_id"] = current["run_id"].split("@")[0]
                    current["quality"]["run_id"] = current["run_id"]
                if current != saved:
                    raise ValueError(f"Group results disagree with trace {trace['execution_id']}.")
            else:
                # A combined model/group filter may depend on later model predictions.
                # Check group membership without consulting those predictions.
                filters = call["arguments"]["filters"]
                run_id = f"{filters['method']}_k{filters['k']}_seed0@{groups.version}"
                run = groups.run(run_id)
                ids = set(run.loc[run.cluster_id.eq(filters["cluster_id"]), "source_id"])
                if run_id not in saved["run_ids"] or any(row["source_id"] not in ids for row in saved["examples"]):
                    raise ValueError(f"Examples disagree with group run {run_id}.")


def load_reviewed_results(directory):
    """Read a complete evaluation and verify that each summary matches its trace."""
    plan = read_json(directory / PLAN_PATH.name)
    rows = read_summary_rows(directory / RESULTS_NAME)
    traces = read_traces(directory / TRACE_NAME)
    expected = execution_plan(plan)
    if len(rows) != len(traces) or len(rows) != len(expected):
        raise ValueError(f"Expected {len(expected)} executions. Found {len(rows)} summaries and {len(traces)} traces.")
    validate_trace_sequence(traces, expected, plan)
    validate_summary_rows(rows, traces, expected)
    verify_group_calls(GroupSnapshot.load(directory, plan), traces)
    return plan, rows, traces


def check_results(directory):
    _, rows, _ = load_reviewed_results(directory)
    pending = [f"{row['case_id']} run {row['repetition']}" for row in rows if row["pass_fail"] == "pending_review"]
    if pending:
        print("Pending review: " + ", ".join(pending))
        return False
    passed = sum(row["pass_fail"] == "pass" for row in rows)
    print(f"Reviewed executions: {passed} passed, {len(rows) - passed} failed.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-plan", action="store_true", help="Regenerate the local evaluation plan and references.")
    mode.add_argument("--live", action="store_true", help="Send the 20 questions to the configured API.")
    mode.add_argument("--resume", type=Path, metavar="DIRECTORY", help="Resume a paused live evaluation.")
    mode.add_argument("--check-results", type=Path, metavar="DIRECTORY", help="Check completed review rows offline.")
    parser.add_argument("--delay", type=float, default=0, metavar="SECONDS", help="Pause between live questions.")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0 or (args.delay and not (args.live or args.resume)):
        parser.error("Use --delay with --live or --resume and specify a non-negative number of seconds.")
    try:
        if args.check_results:
            return 0 if check_results(args.check_results) else 1
        # Never overwrite the submitted review when preparing a plan for a refit.
        if args.resume:
            original = read_json(args.resume / PLAN_PATH.name)
            tools = AnalysisTools(groups=GroupSnapshot.load(args.resume, original))
        elif args.write_plan or args.live:
            tools = AnalysisTools()
        else:
            # Offline checks of the published plan must survive a later group refit.
            submitted = read_json(PLAN_PATH)
            tools = AnalysisTools(groups=GroupSnapshot.load(PLAN_PATH.parent, submitted))
        plan = build_plan(tools)
        if args.write_plan:
            LOCAL_PLAN.parent.mkdir(parents=True, exist_ok=True)
            write_plan(LOCAL_PLAN, plan)
            print(f"Wrote {LOCAL_PLAN}")
        elif args.resume and plan != original:
            raise ValueError("The original evaluation plan no longer matches the available data.")
        elif args.live and read_json(LOCAL_PLAN if LOCAL_PLAN.exists() else PLAN_PATH) != plan:
            raise ValueError("Saved references are out of date. Run python -m scripts.evaluate_agent --write-plan "
                             "and review work/agent_tests.json.")
        elif args.live or args.resume:
            settings = load_api_settings()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            directory = args.resume or OUTPUT_ROOT / f"{stamp}_{uuid4().hex[:8]}"
            with create_client(settings) as client:
                complete = run_evaluation(plan, AnalysisAgent(client, tools), directory, provider=settings.provider,
                                          resume=args.resume is not None, delay=args.delay)
            return 0 if complete else 2
        else:
            if plan != submitted:
                raise ValueError("The submitted references differ from the saved data or configuration.")
            print(f"Verified {len(plan['cases'])} questions and {len(execution_plan(plan))} planned executions offline.")
            for test in plan["cases"]:
                print(f"{test['id']} ({test['repetitions']} run(s)) {test['question']}")
    except (OSError, ValueError, LLMError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
