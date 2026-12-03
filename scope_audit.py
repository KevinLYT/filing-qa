"""Audit the frozen FinanceBench selection offline, without loading predictions or changing eligibility."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from prepare_data import DATA, DOCUMENT_FILE, QUESTION_FILE, REVISION, rows, score_target


# Retrospective coding of the requested answer and published answer for each excluded 10-K item.
# These assignments describe this particular release. They are not training labels or a new split.
REVIEWED_FORMS = {
    "bare_ratio": "02987 03471 03473 03856 04080 04412 04660 04735 05915 06272 10136 10420 10499",
    "bare_days": "04103 06247 06655 10130",
    "turnover_in_prose": "00540 00711",
    "amount_in_prose": "01328",
    "zero_if_undisclosed": "01319",
    "paired_quantities": "00585 01346 01351 02024",
    "judgment_or_direction": (
        "00005 00070 00080 00215 00216 00222 00302 00438 00464 00499 00517 00552 00566 00591 "
        "00678 00684 00685 00702 00735 00757 00790 00799 00956 01091 01107 01244 01254 01981"
    ),
    "entity_or_list": (
        "00476 00521 00563 00746 00859 00995 01009 01028 01077 01079 01148 01163 01275 01279 "
        "01290 01865 01964 02416"
    ),
    "explanation_or_applicability": "00206 00494 00669 00720 00723 00917 01198 01226",
}


def reviewed_ids():
    coded = {}
    for form, suffixes in REVIEWED_FORMS.items():
        for suffix in suffixes.split():
            qid = "financebench_id_" + suffix
            if qid in coded:
                raise ValueError(f"Multiple answer-form assignments for {qid}")
            coded[qid] = form
    return coded


def scalar_candidate(form, answer):
    """Extract only the reviewed scalar and its native unit. No prediction or tolerance is assigned."""
    if form in ("bare_ratio", "bare_days"):
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
            raise ValueError(f"Expected a bare number for {form}")
        return answer, "ratio" if form == "bare_ratio" else "days"
    if form in ("turnover_in_prose", "amount_in_prose"):
        if form == "turnover_in_prose":
            matches = re.findall(r"\b(\d+(?:\.\d+)?)\s+times\b", answer)
            unit = "ratio"
        else:
            matches = re.findall(r"\$\s*(\d+(?:\.\d+)?)\s+million\b", answer)
            unit = "USD_millions"
        if len(matches) != 1:
            raise ValueError(f"Expected one explicitly stated {unit} in the answer")
        return matches[0], unit
    return "", ""


def verify_release(data):
    """Check original sample and document metadata against their committed Git blob hashes."""
    lock = json.loads((data / "raw/source_tree.json").read_bytes())
    if lock["revision"] != REVISION:
        raise ValueError("FinanceBench revision differs from the frozen release")
    entries = {entry["path"]: entry for entry in lock["files"]}
    for filename in (QUESTION_FILE, DOCUMENT_FILE):
        original = (data / "raw" / filename).read_bytes()
        sha = hashlib.sha1(b"blob " + str(len(original)).encode() + b"\0" + original).hexdigest()
        if sha != entries["data/" + filename]["sha"]:
            raise ValueError(f"FinanceBench source bytes differ for {filename}")
    return lock


def scope_rows(data):
    verify_release(data)
    sample = rows(data / "raw" / QUESTION_FILE)
    documents = {r["doc_name"]: r for r in rows(data / "raw" / DOCUMENT_FILE)}
    split = json.loads((data / "splits.json").read_bytes())
    development, held_out = set(split["dev"]), set(split["held_out"])
    exclusions = split["excluded"]
    ids = {r["financebench_id"] for r in sample}
    if len(sample) != len(ids) or len(sample) != split["source_count"]:
        raise ValueError("Unexpected count or duplicate public ID")
    if development & held_out or (development | held_out) & exclusions.keys():
        raise ValueError("Frozen question partitions overlap")
    if development | held_out | exclusions.keys() != ids or len(development | held_out) != split["eligible_count"]:
        raise ValueError("Frozen question partitions do not cover the public sample")

    dev_docs = {r["doc_name"] for r in sample if r["financebench_id"] in development}
    test_docs = {r["doc_name"] for r in sample if r["financebench_id"] in held_out}
    if dev_docs & test_docs:
        raise ValueError("A filing is shared between the frozen development and held-out partitions")
    reviewed = reviewed_ids()
    if set(reviewed) != {qid for qid, reason in exclusions.items() if reason != "not_10k"}:
        raise ValueError("Each excluded 10-K must have exactly one reviewed answer form")

    for number, row in enumerate(sample, 1):
        qid, name = row["financebench_id"], row["doc_name"]
        doc = documents[name]
        target, reason = score_target(row, doc)
        if reason != exclusions.get(qid) or (target is not None) != (qid in development or qid in held_out):
            raise ValueError(f"Current selection disagrees with the frozen split for {qid}")
        partition = "excluded"
        if qid in development:
            partition = "development"
        elif qid in held_out:
            partition = "held_out"
        filing_partition = "outside_evaluated_filings"
        if name in dev_docs:
            filing_partition = "development"
        elif name in test_docs:
            filing_partition = "held_out"
        if target:
            form = "frozen_" + target["unit"]
        elif reason == "not_10k":
            form = "outside_document_scope"
        else:
            form = reviewed[qid]
        value, unit = scalar_candidate(form, row["answer"].strip())
        yield {
            "source_row": number,
            "question_id": qid,
            "doc_name": name,
            "doc_type": doc["doc_type"],
            "question_split": partition,
            "filing_split": filing_partition,
            "frozen_exclusion_reason": reason or "",
            "answer_form": form,
            "candidate_value": value,
            "candidate_unit": unit,
            "question": " ".join(row["question"].split()),
            "published_answer": " ".join(row["answer"].split()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Prepared project data directory")
    parser.add_argument("--out", type=Path, required=True, help="A new audit CSV filename")
    args = parser.parse_args()
    audit = list(scope_rows(args.data))
    with args.out.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=audit[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    excluded_10k = [row for row in audit if row["question_split"] == "excluded" and row["doc_type"] == "10k"]
    print(json.dumps({
        "public_questions": len(audit),
        "question_split": Counter(row["question_split"] for row in audit),
        "excluded_10k": Counter(row["answer_form"] for row in excluded_10k),
        "future_scalar_candidates": sum(bool(row["candidate_unit"]) for row in audit),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
