"""Counts of the knowledge-graph triples in data/med_triples.parquet.

Run ``python -m eval.run_kg_stats`` to write eval/results/kg_triples.json: the total,
per-predicate counts, distinct subjects and objects, the sources, the file path and its sha256.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from src.kg.build_triples import load_triples

DEFAULT_PARQUET = Path("data/med_triples.parquet")
DEFAULT_OUT = Path("eval/results/kg_triples.json")
_CHUNK_BYTES = 1 << 20


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kg_stats(parquet: Path, out: Path) -> dict:
    """Computes the stats of the triples at parquet, writes them to out as JSON and returns them."""
    triples = load_triples(parquet)
    stats = {
        "total": len(triples),
        "per_predicate": dict(sorted(Counter(triple.predicate for triple in triples).items())),
        "distinct_subjects": len({triple.subject for triple in triples}),
        "distinct_objects": len({triple.object for triple in triples}),
        "sources": sorted({triple.source for triple in triples}),
        "path": parquet.as_posix(),
        "sha256": _sha256_file(parquet),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        stats = kg_stats(args.parquet, args.out)
    except (OSError, ValueError) as error:
        print(
            f"Could not read triples from {args.parquet.as_posix()} or write {args.out.as_posix()}:"
            f" {type(error).__name__}.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"{stats['total']} triples, {len(stats['per_predicate'])} predicates -> {args.out.as_posix()}")


if __name__ == "__main__":
    main()
