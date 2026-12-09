"""Check the locked Python environment and prepare retrieval for the two agent demos."""
import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ("LOCKHEEDMARTIN_2021_10K", "NIKE_2019_10K")


def packages():
    pins = (ROOT / "results/held-out-final/dependencies.txt").read_text(encoding="utf-8-sig").splitlines()
    mismatch = []
    for line in filter(None, pins):
        name, expected = line.split("==", 1)
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            mismatch.append(name)
    if mismatch:
        print(f"{len(mismatch)} of {len(pins)} packages need installation or an update.")
        return 10
    print(f"All {len(pins)} locked package versions verified.")
    return 0


def prepare_retrieval():
    from hybrid_search import HybridSearch, build_index, cache_path, read_chunks
    from setup_retrieval import prepare

    prepare()
    index_dir = ROOT / "data/index"
    plan = json.loads((ROOT / "results/hybrid-dev/manifest.json").read_text(encoding="utf-8"))
    for doc in DOCS:
        source = index_dir / (doc + ".jsonl")
        if hashlib.sha256(source.read_bytes()).hexdigest() != plan["filing_index_sha256"][doc]:
            raise ValueError(f"The text index has changed for {doc}. Restore the original from the ZIP.")
        chunks = read_chunks(source)
        path = cache_path(doc, index_dir)
        if not path.exists():
            print(f"Building a missing vector index for {doc} ...", flush=True)
        # The project reuses matching vectors and rebuilds a cache when its fingerprint changes.
        build_index(doc, index_dir, chunks)
        # Production search validates the fingerprint against the ordered source chunks and dense assets.
        search = HybridSearch.for_document(doc, index_dir, chunks)
        archived_hash = plan["hybrid_index_signatures"][doc]["npz_sha256"]
        matches_release = hashlib.sha256(path.read_bytes()).hexdigest() == archived_hash
        print(f"{doc}: {len(search.chunks)} chunks; " + ("frozen index verified." if matches_release else "local rebuild verified by fingerprint."))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("packages", "retrieval"))
    args = parser.parse_args()
    raise SystemExit(packages() if args.stage == "packages" else prepare_retrieval())
