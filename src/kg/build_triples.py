"""Build a reproducible, SHARED knowledge subset from the public Hetionet v1.0 graph.

Run ``python -m src.kg.build_triples`` to download the upstream TSV/SIF files and
build ``data/med_triples.parquet``. Use ``--nodes`` and ``--edges`` to rebuild offline.
The cap balances predicates, then subjects, instead of depending on input order.
Source hashes and the selection policy are stored as Parquet metadata, not columns.
"""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pq

from src.core.constants import SHARED
from src.core.schemas import Triple

# Hetionet metaedge abbreviation -> the predicate of its triples. Edges of other metaedges are skipped.
DEFAULT_METAEDGES = {
    "CtD": "treats",
    "CpD": "palliates",
    "DaG": "associates_gene",
    "DpS": "presents_symptom",
    "CcSE": "causes_side_effect",
    "DrD": "resembles",
}
# The columns of the parquet file build_triples writes, in this order.
TRIPLE_COLUMNS = ["subject", "predicate", "object", "tenant_scope", "source"]

_SOURCE = "hetionet-v1.0"
_NODES_URL = "https://raw.githubusercontent.com/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-nodes.tsv"
_EDGES_URL = (
    "https://media.githubusercontent.com/media/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz"
)
_NODES_COLUMNS = ["id", "name", "kind"]
_EDGES_COLUMNS = ["source", "metaedge", "target"]
_SELECTION_POLICY = "predicate-subject-round-robin-sha256-v1"


def _read_header(reader: csv.DictReader, path: Path, columns: list[str]) -> None:
    """Reject accidental Git LFS pointers and files with the wrong schema."""
    header = reader.fieldnames
    if header and header[0].startswith("version https://git-lfs.github.com/spec/"):
        raise ValueError(f"{path}: Git LFS pointer; download the edges from {_EDGES_URL}")
    if header != columns:
        raise ValueError(f"{path}: expected tab-separated header {columns!r}; got {header!r}")


def _read_rows(path: Path, columns: list[str]) -> Iterator[tuple[int, dict[str, str]]]:
    """Read plain or gzipped TSV, handling CRLF and preserving node names."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        _read_header(reader, path, columns)
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: expected {len(columns)} nonempty fields")
            yield reader.line_num, row


@contextmanager
def _atomic_path(destination: Path) -> Iterator[Path]:
    """Replace a file only after success; clean up partial downloads or writes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        prefix=f".{destination.stem}-", suffix=destination.suffix, dir=destination.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        yield temporary_path
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _download_file(url: str, destination: Path, columns: list[str]) -> None:
    """Fetch a complete file and check its format before publishing it."""
    request = Request(url, headers={"User-Agent": "AegisMed-4M-Hetionet/1.0"})
    with _atomic_path(destination) as temporary_path:
        with urlopen(request, timeout=30) as response, temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        # Exhausting the reader also detects truncated gzip streams/CRC errors.
        for _ in _read_rows(temporary_path, columns):
            pass


def _node_names(path: Path) -> dict[str, str]:
    """Resolve identifiers without guessing names or silently replacing conflicts."""
    names = {}
    for line, node in _read_rows(path, _NODES_COLUMNS):
        identifier, name = node["id"], node["name"]
        if identifier in names and names[identifier] != name:
            raise ValueError(f"{path}:{line}: conflicting names for node {identifier!r}")
        names[identifier] = name
    return names


def _round_robin(groups: Iterable[Iterable[Triple]]) -> Iterator[Triple]:
    """Take one item per group per round, retiring groups as they are exhausted."""
    active = deque(iter(group) for group in groups)
    while active:
        group = active.popleft()
        triple = next(group, None)
        if triple is not None:
            yield triple
            active.append(group)


def _stable_key(parts: tuple[str, ...]) -> tuple[bytes, tuple[str, ...]]:
    """Stable ordering independent of Python's randomized hash and file ordering."""
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).digest(), parts


def _balance_subjects(triples: list[Triple]) -> Iterator[Triple]:
    """Cover subjects before giving high-degree subjects additional relations."""
    subjects = defaultdict(list)
    for triple in triples:
        subjects[triple.subject].append(triple)
    groups = [
        sorted(subjects[subject], key=lambda t: _stable_key((t.subject, t.predicate, t.object)))
        for subject in sorted(subjects, key=lambda name: _stable_key((name,)))
    ]
    return _round_robin(groups)


def _select_triples(triples: list[Triple], limit: int) -> list[Triple]:
    """Balance relation families so side effects do not crowd out smaller ones."""
    predicates = defaultdict(list)
    for triple in triples:
        predicates[triple.predicate].append(triple)
    groups = (_balance_subjects(predicates[predicate]) for predicate in DEFAULT_METAEDGES.values())
    return list(islice(_round_robin(groups), limit))


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _parquet_schema(nodes_tsv: Path, edges_sif: Path, max_triples: int) -> pa.Schema:
    """Keep the frozen columns and attach reproducibility details as metadata."""
    metadata = {
        "source": _SOURCE,
        "nodes_sha256": _sha256_file(nodes_tsv),
        "edges_sha256": _sha256_file(edges_sif),
        "selection_policy": _SELECTION_POLICY,
        "max_triples": str(max_triples),
    }
    return pa.schema([pa.field(column, pa.string()) for column in TRIPLE_COLUMNS], metadata=metadata)


def download_hetionet(dest: Path) -> tuple[Path, Path]:
    """Download the official files; retain gzip edges, which parse_hetionet reads.

    Downloads replace files atomically after validation. Network/format errors
    propagate, so a failed transfer never silently becomes a smaller graph.
    """
    dest.mkdir(parents=True, exist_ok=True)
    nodes = dest / "hetionet-v1.0-nodes.tsv"
    edges = dest / "hetionet-v1.0-edges.sif.gz"
    _download_file(_NODES_URL, nodes, _NODES_COLUMNS)
    _download_file(_EDGES_URL, edges, _EDGES_COLUMNS)
    return nodes, edges


def parse_hetionet(
    nodes_tsv: Path, edges_sif: Path, metaedges: dict[str, str] = DEFAULT_METAEDGES
) -> list[Triple]:
    """Return distinct named triples in first-seen order for exactly metaedges.

    A missing node on a selected edge raises with its file and line number.
    Unmapped edges are skipped before endpoint resolution. Node-kind filtering
    is intentionally not applied: equal names deduplicate across node kinds.
    """
    if not metaedges:
        return []
    names = _node_names(nodes_tsv)
    triples, seen = [], set()
    for line, edge in _read_rows(edges_sif, _EDGES_COLUMNS):
        if edge["metaedge"] not in metaedges:
            continue
        try:
            subject, obj = names[edge["source"]], names[edge["target"]]
        except KeyError as error:
            raise ValueError(f"{edges_sif}:{line}: unknown node id {error.args[0]!r}") from error
        triple = Triple(
            subject=subject,
            predicate=metaedges[edge["metaedge"]],
            object=obj,
            tenant_scope=SHARED,
            source=_SOURCE,
        )
        if triple not in seen:
            seen.add(triple)
            triples.append(triple)
    return triples


def build_triples(nodes_tsv: Path, edges_sif: Path, out_path: Path, max_triples: int = 50_000) -> int:
    """Write distinct triples with balanced coverage and exactly TRIPLE_COLUMNS.

    Zero produces an empty, string-typed Parquet file; a negative/non-integer
    cap raises. Parent folders are created. A failed build preserves the old
    output. All selection follows parsing and de-duplication.
    """
    if isinstance(max_triples, bool) or not isinstance(max_triples, int):
        raise TypeError("max_triples must be an integer")
    if max_triples < 0:
        raise ValueError("max_triples must be nonnegative")
    triples = _select_triples(parse_hetionet(nodes_tsv, edges_sif), max_triples)
    table = pa.Table.from_pylist(
        [triple.model_dump() for triple in triples], schema=_parquet_schema(nodes_tsv, edges_sif, max_triples)
    )
    with _atomic_path(out_path) as temporary_path:
        pq.write_table(table, temporary_path, compression="zstd")
    return len(triples)


def load_triples(path: Path) -> list[Triple]:
    """One Triple per row of the parquet file at path, in file order, every field as stored."""
    table = pq.ParquetFile(path).read()
    if table.column_names != TRIPLE_COLUMNS:
        raise ValueError(f"{path}: expected columns {TRIPLE_COLUMNS!r}; got {table.column_names!r}")
    return [Triple(**row) for row in table.to_pylist()]


def _main() -> None:
    """Build online or offline and emit machine-readable artifact diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, help="Local nodes TSV (optionally .gz)")
    parser.add_argument("--edges", type=Path, help="Local edges SIF (optionally .gz)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/hetionet"))
    parser.add_argument("--output", type=Path, default=Path("data/med_triples.parquet"))
    parser.add_argument("--max-triples", type=int, default=50_000)
    args = parser.parse_args()
    if (args.nodes is None) != (args.edges is None):
        parser.error("--nodes and --edges must be provided together")
    if args.max_triples < 0:
        parser.error("--max-triples must be nonnegative")
    nodes, edges = (args.nodes, args.edges) if args.nodes else download_hetionet(args.raw_dir)
    written = build_triples(nodes, edges, args.output, args.max_triples)
    table = pq.ParquetFile(args.output).read()
    diagnostics = {
        "output": str(args.output),
        "rows": written,
        "bytes": args.output.stat().st_size,
        "sha256": _sha256_file(args.output),
        "predicates": dict(sorted(Counter(table["predicate"].to_pylist()).items())),
        "metadata": {key.decode(): value.decode() for key, value in table.schema.metadata.items()},
    }
    print(json.dumps(diagnostics, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
