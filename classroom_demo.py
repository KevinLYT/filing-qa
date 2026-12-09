"""Run one selected development question through the project's normal model and scoring functions."""
import argparse
import asyncio
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from time import perf_counter


# Row names are used only to display evidence after scoring. No page or answer enters a model input.
CASES = {
    "Amazon": ("financebench_id_08286", ["B1"], ["Net income"]),
    "Lockheed": ("financebench_id_03031", ["B1", "Ours"], ["Total current assets", "Total current liabilities"]),
    "Nike": ("financebench_id_03531", ["B2"], ["Total current assets"]),
}


def show_passage(trace, labels):
    chunks = trace.get("retrieved_chunks", [])
    if not chunks:
        return
    print("  First retrieval:", chunks[0]["chunk_id"])
    cited = {(c["doc_name"], c["pdf_page"], c["chunk_id"]) for c in trace.get("citations", [])}
    ordered = sorted(chunks, key=lambda c: (c["doc_name"], c["pdf_page"], c["chunk_id"]) not in cited)
    for chunk in ordered:
        lines = [s.strip() for s in chunk["text"].splitlines()]
        matches = [s for s in lines if any(re.match(re.escape(label) + r"\s+(?=[\d$(])", s, re.I) for label in labels)]
        if not matches:
            continue
        print(f"  Visible passage: {chunk['chunk_id']} | PDF page {chunk['pdf_page']}")
        headers = [s for s in lines if re.match(r"^\((?:dollars )?in (?:thousands|millions)|^(?:(?:19|20)\d{2}\s+)+(?:19|20)\d{2}$", s, re.I)]
        for line in headers[:2] + matches[:len(labels)]:
            print("    " + line)
        return
    print("  No matching table row in the retrieved passages.")


def describe_trace(trace, grade, labels):
    outcome = trace["status"]
    answer = f"{trace['value']:,} {trace['unit']}" if outcome == "answered" else outcome
    print(f"\n{trace['system']} | {answer}")
    print(f"  Numeric: {grade['outcome']} | Citation: {grade['automatic_citation']['status']}"
          f" | Calls: {trace['model_calls']} | Seconds: {trace['elapsed_seconds']:.2f}")
    comparison = grade.get("numeric_comparison") or {}
    if comparison.get("gold_unit") == "USD" and "absolute_error" in comparison:
        error = Decimal(comparison["absolute_error"]) / 1_000_000
        allowed = Decimal(comparison["allowed_absolute_error"]) / 1_000_000
        print(f"  Absolute difference: {error:f} million USD | Allowed: {allowed:f} million USD")
    show_passage(trace, labels)
    if trace.get("citations"):
        print("  First submitted citation:", trace["citations"][0]["chunk_id"])
    if trace["system"] == "B2":
        actions = [s["tool_call"]["name"] for s in trace.get("steps", []) if s.get("tool_call")]
        if actions:
            print("  Tools:", " -> ".join(actions))
    if trace["system"] == "Ours":
        roles = [e["role"] for e in trace.get("graph_events", []) if e.get("event") == "node"]
        if roles:
            print("  Roles:", " -> ".join(roles))
    if trace.get("end_reason"):
        print("  Stop:", trace["end_reason"])
    if outcome not in {"answered", "refusal"}:
        print("  Run issue:", trace.get("error_type") or outcome, trace.get("failure_stage", ""))


async def run(args):
    sys.path.insert(0, str(args.project_root.resolve()))
    from langsmith import tracing_context
    from run_baselines import DATA, configuration, generation_settings, read_rows, run_one, write_json
    from run_comparison import AGENTS, make_manifest, run_lock, run_question, store_or_match_manifest

    qid, systems, labels = CASES[args.case]
    questions = {q["question_id"]: q for q in read_rows(DATA / "questions.jsonl")}
    split = json.loads((DATA / "splits.json").read_bytes())
    if qid not in split["dev"] or qid in split["held_out"]:
        raise ValueError("Only frozen development questions may be used here.")
    question = questions[qid]
    started = perf_counter()
    print(f"\nLIVE | {args.case} | {qid} | {question['doc_name']}")
    print(question["question"])
    config = configuration(False, True)
    print(f"Model: {config[1]}\nStarting fresh predictions ...")
    settings = generation_settings(config[1])
    protocol = argparse.Namespace(scope="classroom-dev", systems=systems, hosted=False, frozen_from=None,
                                  retrieval="hybrid" if any(s in AGENTS for s in systems) else "bm25")
    manifest = make_manifest(protocol, config, [qid], questions)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder), tracing_context(enabled=False):
        if any(p.name not in {".run.lock", "diagnostics.log"} for p in folder.iterdir()):
            raise ValueError("Choose a fresh results directory for every classroom run.")
        store_or_match_manifest(folder, manifest, resume=False)
        for system in systems:
            print(f"  Running {system} ...", flush=True)
            if system in AGENTS:
                trace = await run_question(question, config, system=system, dialogue=AGENTS[system], retrieval=protocol.retrieval)
            else:
                trace = run_one(question, system, config, settings, export=False)
            trace["run_sha256"] = manifest["run_sha256"]
            write_json(folder / system / f"{qid}.json", trace)
            print(f"  {system} returned {trace['status']}.", flush=True)

        # Score the saved traces only after all predictions have been written.
        from evaluate import score_run
        scores = score_run(folder)
        gold = next(r for r in read_rows(DATA / "evaluation" / "gold.jsonl") if r["question_id"] == qid)
        for row in scores["rows"]:
            trace = json.loads((folder / row["system"] / f"{qid}.json").read_bytes())
            describe_trace(trace, row, labels)
        print(f"\nEvaluator reference: {Decimal(gold['value']):,f} {gold['unit']}")
        print(f"Case elapsed: {perf_counter() - started:.2f}s | Saved: {folder}")
        return int(any(r["outcome"] in {"api_error", "input_error", "missing_prediction"} for r in scores["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    sys.exit(asyncio.run(run(parser.parse_args())))
