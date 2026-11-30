"""Knowledge-graph triple builder for AegisMed-4M: Hetionet v1.0 edges in, name triples out, saved as parquet.

Owner: M5. What each function must do, and the acceptance tests that check it, are in docs/tasks/M5.md.
"""

from pathlib import Path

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


def download_hetionet(dest: Path) -> tuple[Path, Path]:
    """Downloads the Hetionet v1.0 node and edge files into dest; returns their paths for parse_hetionet."""
    raise NotImplementedError("M5: see docs/tasks/M5.md")


def parse_hetionet(
    nodes_tsv: Path, edges_sif: Path, metaedges: dict[str, str] = DEFAULT_METAEDGES
) -> list[Triple]:
    """One SHARED triple per distinct (source name, predicate, target name) of the mapped edges."""
    raise NotImplementedError("M5: see docs/tasks/M5.md")


def build_triples(nodes_tsv: Path, edges_sif: Path, out_path: Path, max_triples: int = 50_000) -> int:
    """Writes at most max_triples parsed triples to out_path as parquet; returns how many rows it wrote."""
    raise NotImplementedError("M5: see docs/tasks/M5.md")


def load_triples(path: Path) -> list[Triple]:
    """One Triple per row of the parquet file at path, in file order, every field as stored."""
    raise NotImplementedError("M5: see docs/tasks/M5.md")
