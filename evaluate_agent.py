"""Prepare references and run or review the user's 20-question API evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agent import AnalysisAgent, append_trace
from common import ROOT, digest, read_json
from llm_client import LLMError, OpenAIClient, load_api_settings
from tools import AnalysisTools

PLAN_PATH = ROOT / "agent_tests.json"
OUTPUT_ROOT = ROOT / "work/agent_evaluation"
TRACE_NAME = "agent_traces.jsonl"
RESULTS_NAME = "agent_results.csv"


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
             {"split": "fit", "run_id": fit["run_id"], "n": fit["n"], **fit["training_audit"]},
             "Give the fit count, retained duplicate groups and excluded conflicting rows, with the fit run reference."),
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
             "Report the seed-0 group size and the top two closest members with exact texts, source IDs and run.", repeat=True),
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
             "Report the total and Card delivery count for that seed-0 group. Cite its run."),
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
    return {"version": 1, "configuration_sha256": digest(tools.root / "config.json"), "cases": cases}


def execution_plan(plan):
    return [(case, repetition) for case in plan["cases"] for repetition in range(1, case["repetitions"] + 1)]


def write_plan(path, plan):
    path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def initial_verdict(test, trace):
    if trace["status"] == "failed":
        return "fail", trace["error"]["code"] + " — " + trace["error"]["message"]
    if test["requires_evidence"] and not any(call["result"]["ok"] for call in trace["calls"]):
        return "fail", "The question requires saved evidence and no tool call succeeded."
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


def run_evaluation(plan, agent, directory):
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Recording evaluation in {directory}", flush=True)
    write_plan(directory / PLAN_PATH.name, plan)
    with (directory / RESULTS_NAME).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for number, (test, repetition) in enumerate(execution_plan(plan), start=1):
            trace = agent.answer(test["question"], trace_path=None)
            trace.update({"case_id": test["id"], "repetition": repetition})
            append_trace(directory / TRACE_NAME, trace)
            row = summary_row(test, repetition, trace, number)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"{number:02d} {test['id']} run {repetition} {row['pass_fail']}", flush=True)


def check_results(directory):
    plan = read_json(directory / PLAN_PATH.name)
    with (directory / RESULTS_NAME).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (directory / TRACE_NAME).open(encoding="utf-8") as stream:
        traces = [json.loads(line) for line in stream]
    expected = execution_plan(plan)
    if len(rows) != len(traces) or len(rows) != len(expected):
        raise ValueError(f"Expected {len(expected)} executions. Found {len(rows)} summaries and {len(traces)} traces.")
    if len({trace["execution_id"] for trace in traces}) != len(expected):
        raise ValueError("Execution IDs must be unique.")
    pending = []
    for line_number, ((test, repetition), row, trace) in enumerate(zip(expected, rows, traces), start=1):
        expected_row = summary_row(test, repetition, trace, line_number)
        if (trace["case_id"], trace["repetition"], trace["question"], trace["configuration_sha256"]) != (
                test["id"], repetition, test["question"], plan["configuration_sha256"]):
            raise ValueError(f"Trace {line_number} does not match its evaluation case or configuration.")
        for key, value in expected_row.items():
            if key not in {"pass_fail", "review_notes"} and row.get(key) != ("" if value is None else str(value)):
                raise ValueError(f"Summary row {line_number} and its trace disagree for {key}.")
        verdict = row["pass_fail"].strip().lower()
        if verdict == "pending_review":
            pending.append(f"{test['id']} run {repetition}")
        elif verdict not in {"pass", "fail"} or (verdict == "fail" and not row["review_notes"].strip()):
            raise ValueError(f"Enter pass or fail and explain each failure. Check summary row {line_number}.")
        elif verdict == "pass" and expected_row["pass_fail"] == "fail":
            raise ValueError(f"The recorded failure in summary row {line_number} cannot be graded pass.")
    if pending:
        print("Pending review: " + ", ".join(pending))
        return False
    passed = sum(row["pass_fail"].strip().lower() == "pass" for row in rows)
    print(f"Reviewed executions: {passed} passed, {len(rows) - passed} failed.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-plan", action="store_true", help="Regenerate the local evaluation plan and references.")
    mode.add_argument("--live", action="store_true", help="Send the 20 questions to the configured API.")
    mode.add_argument("--check-results", type=Path, metavar="DIRECTORY", help="Check completed review rows offline.")
    args = parser.parse_args()
    try:
        if args.check_results:
            return 0 if check_results(args.check_results) else 1
        tools = AnalysisTools()
        plan = build_plan(tools)
        if args.write_plan:
            write_plan(PLAN_PATH, plan)
            print(f"Wrote {PLAN_PATH}")
        elif read_json(PLAN_PATH) != plan:
            raise ValueError("Saved references are out of date. Run python evaluate_agent.py --write-plan and review the diff.")
        elif args.live:
            settings = load_api_settings()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            directory = OUTPUT_ROOT / f"{stamp}_{uuid4().hex[:8]}"
            with OpenAIClient(settings) as client:
                run_evaluation(plan, AnalysisAgent(client, tools), directory)
        else:
            print(f"Verified {len(plan['cases'])} questions and {len(execution_plan(plan))} planned executions offline.")
            for test in plan["cases"]:
                print(f"{test['id']} ({test['repetitions']} run(s)) {test['question']}")
    except (OSError, ValueError, LLMError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
