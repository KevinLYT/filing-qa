"""Evaluate the frozen B1 retriever on every 10-K question in the pinned public sample."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from prepare_data import DOCUMENT_FILE, QUESTION_FILE, rows
from retrieve_b1 import read_filing, retrieve
from scope_audit import verify_release


ROOT = Path(__file__).resolve().parent
RUNS = {"dev": "hybrid-dev", "held_out": "held-out-final"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rank_document(task):
    """Search one full filing. Workers receive only question text, identifiers and filing metadata."""
    root, document, queries, index_hash, locked_pdf = task
    name = document["doc_name"]
    if index_hash:
        index = root / "data" / "index" / f"{name}.jsonl"
        if hashlib.sha256(index.read_bytes()).hexdigest() != index_hash:
            raise ValueError(f"Text index differs from the frozen experiment: {name}")
        chunks = rows(index)
    else:
        pdf = root / "data" / "filings" / f"{name}.pdf"
        if not pdf.is_file():
            raise FileNotFoundError(f"Missing {pdf.name}. Restore the pinned PDFs with prepare_data.py fetch.")
        content = pdf.read_bytes()
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob != locked_pdf["sha"] or len(content) != locked_pdf["size"]:
            raise ValueError(f"Unexpected filing version: {pdf.name}")
        _, chunks = read_filing(pdf, name, document["company"], document["doc_period"])
    if not chunks or any(c["doc_name"] != name for c in chunks):
        raise ValueError(f"Invalid document-scoped index: {name}")
    result = {}
    for qid, question in queries:
        hits = retrieve(question, chunks, limit=4)
        result[qid] = [(h["chunk_id"], h["pdf_page"]) for h in hits]
    return result


def page_metrics(doc_name, annotations, hits):
    """Compare physical PDF pages. Different chunks on one page count once for coverage."""
    if not annotations or any(e["doc_name"] != doc_name for e in annotations):
        raise ValueError("Missing annotations or evidence outside the assigned filing")
    indices = [e["evidence_page_num"] for e in annotations]
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Invalid zero-based evidence page")
    relevant = {index + 1 for index in indices}
    found = [page for _, page in hits]
    return {
        "annotated_pdf_pages": json.dumps(sorted(relevant)),
        "hit_at_1": int(bool(relevant.intersection(found[:1]))),
        "hit_at_4": int(bool(relevant.intersection(found[:4]))),
        "all_pages_at_4": int(relevant.issubset(found[:4])),
    }


def audit(root, workers):
    data = root / "data"
    lock = verify_release(data)
    split = read_json(data / "splits.json")
    scope = {qid: group for group in RUNS for qid in split[group]}
    docs = {d["doc_name"]: d for d in rows(data / "raw" / DOCUMENT_FILE)}
    raw = rows(data / "raw" / QUESTION_FILE)
    ten_ks = [q for q in raw if docs[q["doc_name"]]["doc_type"].lower() == "10k"]
    by_id = {q["financebench_id"]: q for q in ten_ks}
    if len(by_id) != len(ten_ks) or len(scope) != split["eligible_count"] or not scope.keys() <= by_id.keys():
        raise ValueError("Duplicate or missing IDs in the sample or frozen split")
    pdfs = {entry["path"]: entry for entry in lock["files"]}
    index_hashes = {}
    for group, run_name in RUNS.items():
        manifest = read_json(root / "results" / run_name / "manifest.json")
        expected_docs = {by_id[qid]["doc_name"] for qid in split[group]}
        if set(manifest["filing_index_sha256"]) != expected_docs or list(manifest["question_ids"]) != split[group]:
            raise ValueError(f"Split and archived manifest disagree: {run_name}")
        index_hashes.update(manifest["filing_index_sha256"])
    queries = defaultdict(list)
    for qid, q in sorted(by_id.items()):
        queries[q["doc_name"]].append((qid, q["question"]))
    tasks = [(root, docs[name], questions, index_hashes.get(name), pdfs[f"pdfs/{name}.pdf"])
             for name, questions in sorted(queries.items())]
    rankings = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(rank_document, tasks):
            rankings.update(result)
    if rankings.keys() != by_id.keys():
        raise ValueError("Some 10-K questions have no recorded retrieval result")

    # Reference pages and saved model traces enter only after every blind ranking is complete.
    table = []
    for qid, q in sorted(by_id.items()):
        name = q["doc_name"]
        group = scope.get(qid, "excluded_10k")
        hits = rankings[qid]
        frozen_match = ""
        if group in RUNS:
            path = root / "results" / RUNS[group] / "B1" / f"{qid}.json"
            trace = read_json(path)
            saved = [(c["chunk_id"], c["pdf_page"]) for c in trace["retrieved_chunks"]]
            if trace["question_id"] != qid or trace["system"] != "B1" or saved != hits:
                raise ValueError(f"Ranking differs from the archived B1 run for {group}/{qid}")
            frozen_match = 1
        table.append({
            "question_id": qid, "doc_name": name, "split": group,
            "ranked_chunk_ids": json.dumps([cid for cid, _ in hits]),
            "ranked_pdf_pages": json.dumps([page for _, page in hits]),
            **page_metrics(name, q["evidence"], hits), "frozen_ranking_match": frozen_match,
        })
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root holding the restored FinanceBench data")
    parser.add_argument("--out", type=Path, required=True, help="New output CSV path")
    parser.add_argument("--workers", type=int, default=4, help="Number of filings to process concurrently")
    args = parser.parse_args()
    if args.workers < 1 or args.out.exists():
        parser.error("Use a positive worker count and a new output file")
    table = audit(args.root.resolve(), args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for group in ["dev", "held_out", "excluded_10k", "all"]:
        selected = [r for r in table if group == "all" or r["split"] == group]
        counts = [sum(r[col] for r in selected) for col in ("hit_at_1", "hit_at_4", "all_pages_at_4")]
        print(f"{group}: {len(selected)} questions, {len({r['doc_name'] for r in selected})} filings, "
              f"hit@1={counts[0]}, hit@4={counts[1]}, all-pages@4={counts[2]}")


if __name__ == "__main__":
    main()
