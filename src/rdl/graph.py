"""One clinic's tables as a relational graph, one separate subgraph per admission to score.

Rows are nodes and foreign keys are edges, the view of relational deep learning (Fey et al. 2024). A subgraph
holds only what is known at its admission's discharge: the patient, the admission itself, the earlier stays,
and the labs and prescriptions of those stays. No two subgraphs share a node, so neither a later row nor
another patient's row can reach an admission, whatever the model's depth. Columns and scales are fixed:
nothing is fitted to the rows, and no row's readmitted_30d is read.
"""

import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import torch
from torch_geometric.data import HeteroData

from src.core.constants import BIOMARKER_UNITS, REF_RANGES, TENANTS

Row = Mapping[str, Any]
Rows = Mapping[str, Sequence[Row]]
EdgeType = tuple[str, str, str]

BIOMARKERS = tuple(BIOMARKER_UNITS)
SEXES = ("F", "M")
CODE_BUCKETS = 16
DRUG_BUCKETS = 8
DAYS_PER_YEAR = 365.25
YEARS_PER_AGE_UNIT = 100.0
DAYS_PER_STAY_UNIT = 10.0
MAX_AGE_UNITS = 1.5
MAX_STAY_UNITS = 10.0
MAX_YEARS_AGO = 10.0
MAX_REF_RANGES_AWAY = 10.0

# The length of each node type's feature vector, as the functions below build it.
NODE_DIMS = {
    "patient": 2 + len(SEXES),
    "admission": 4 + CODE_BUCKETS,
    "lab": 3 * len(BIOMARKERS) + 2,
    "prescription": 2 + DRUG_BUCKETS,
}
_LINKS: tuple[EdgeType, ...] = (
    ("lab", "of_stay", "admission"),
    ("lab", "of_patient", "patient"),
    ("prescription", "of_stay", "admission"),
    ("prescription", "of_patient", "patient"),
    ("admission", "of_patient", "patient"),
)
_REVERSED = {link: (link[2], f"rev_{link[1]}", link[0]) for link in _LINKS}
EDGE_TYPES: tuple[EdgeType, ...] = (*_LINKS, *_REVERSED.values())


def tenant_of(rows: Rows) -> str:
    """The one tenant of all rows; ValueError for rows of two tenants, of no tenant, or no rows."""
    tenants = {row["tenant_id"] for table in rows.values() for row in table}
    if len(tenants) != 1 or not tenants <= set(TENANTS):
        raise ValueError("The rows must all belong to one clinic.")
    return tenants.pop()


def build_graph(rows: Rows, admissions: Sequence[Row]) -> HeteroData:
    """The subgraphs of `admissions` in order; `graph["admission"].target` is the node of each one."""
    patients = {row["patient_id"]: row for row in rows["patients"]}
    stays, labs, drugs = (_by_patient(rows[t]) for t in ("admissions", "lab_panels", "prescriptions"))
    parts = _Parts()
    for admission in admissions:
        patient_id = admission["patient_id"]
        known = _known_at_discharge(
            admission, stays.get(patient_id, []), labs.get(patient_id, []), drugs.get(patient_id, [])
        )
        parts.add(admission, patients.get(patient_id), *known)
    return parts.graph()


def _by_patient(table: Sequence[Row]) -> dict[str, list[Row]]:
    """The rows of each patient; rows that name no patient belong to nobody."""
    groups: dict[str, list[Row]] = {}
    for row in table:
        if row["patient_id"] is not None:
            groups.setdefault(row["patient_id"], []).append(row)
    return groups


def _known_at_discharge(
    admission: Row, stays: list[Row], labs: list[Row], drugs: list[Row]
) -> tuple[list[Row], list[Row], list[Row]]:
    """The earlier stays, labs and prescriptions of the same patient known at the admission's discharge.

    An earlier stay was admitted strictly before this one and discharged on or before its discharge. A lab or
    prescription is dated on or before the discharge and belongs to this stay, an earlier one or none. A row
    with no date is not known, and at an unknown discharge date no dated row is.
    """
    admit, cutoff = admission["admit_date"], admission["discharge_date"]
    if cutoff is None:
        return [], [], []
    earlier = [
        stay
        for stay in stays
        if None not in (admit, stay["admit_date"], stay["discharge_date"])
        and stay["admit_date"] < admit
        and stay["discharge_date"] <= cutoff
    ]
    stay_ids = {None, admission["admission_id"], *(stay["admission_id"] for stay in earlier)}

    def known(table: list[Row], day: str, key: str) -> list[Row]:
        dated = [row for row in table if row[day] is not None and row[day] <= cutoff]
        return sorted((r for r in dated if r["admission_id"] in stay_ids), key=lambda r: (r[day], r[key]))

    earlier.sort(key=lambda stay: (stay["admit_date"], stay["admission_id"]))
    return earlier, known(labs, "taken_at", "panel_id"), known(drugs, "start_date", "rx_id")


@dataclass
class _Parts:
    """Nodes and edges collected subgraph by subgraph."""

    nodes: dict[str, list[list[float]]] = field(default_factory=lambda: {name: [] for name in NODE_DIMS})
    edges: dict[EdgeType, list[tuple[int, int]]] = field(default_factory=lambda: {e: [] for e in _LINKS})
    targets: list[int] = field(default_factory=list)

    def add(
        self, admission: Row, patient: Row | None, earlier: list[Row], labs: list[Row], drugs: list[Row]
    ) -> None:
        cutoff = admission["discharge_date"]
        patient_node = self._node("patient", _patient_features(patient, cutoff))
        stay_nodes = {}
        for stay in (admission, *earlier):
            features = _stay_features(stay, cutoff, is_target=stay is admission)
            stay_nodes[stay["admission_id"]] = self._linked("admission", features, patient_node, None)
        self.targets.append(stay_nodes[admission["admission_id"]])
        latest = _latest_of_each_test(labs)
        for lab in labs:
            stay_node = stay_nodes.get(lab["admission_id"])
            features = _lab_features(lab, cutoff, is_latest=lab["panel_id"] in latest)
            self._linked("lab", features, patient_node, stay_node)
        for drug in drugs:
            stay_node = stay_nodes.get(drug["admission_id"])
            self._linked("prescription", _drug_features(drug, cutoff), patient_node, stay_node)

    def graph(self) -> HeteroData:
        data = HeteroData()
        for name, width in NODE_DIMS.items():
            data[name].x = torch.tensor(self.nodes[name], dtype=torch.float32).reshape(-1, width)
        for link, pairs in self.edges.items():
            edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).t().contiguous()
            data[link].edge_index = edge_index
            data[_REVERSED[link]].edge_index = edge_index.flip(0)
        data["admission"].target = torch.tensor(self.targets, dtype=torch.long)
        return data

    def _node(self, name: str, features: list[float]) -> int:
        self.nodes[name].append(features)
        return len(self.nodes[name]) - 1

    def _linked(self, name: str, features: list[float], patient_node: int, stay_node: int | None) -> int:
        node = self._node(name, features)
        self.edges[(name, "of_patient", "patient")].append((node, patient_node))
        if stay_node is not None:
            self.edges[(name, "of_stay", "admission")].append((node, stay_node))
        return node


def _patient_features(patient: Row | None, cutoff: date | None) -> list[float]:
    birth_date = patient["birth_date"] if patient else None
    sex = (patient["sex"] if patient else None) or ""
    years = _years_between(birth_date, cutoff)
    age = _clipped(years / YEARS_PER_AGE_UNIT, MAX_AGE_UNITS) if years is not None else 0.0
    return [age, float(years is None), *(float(sex[:1].upper() == letter) for letter in SEXES)]


def _stay_features(stay: Row, cutoff: date | None, *, is_target: bool) -> list[float]:
    admit, discharge = stay["admit_date"], stay["discharge_date"]
    known = admit is not None and discharge is not None
    days = (discharge - admit).days if known else 0
    length = _clipped(days / DAYS_PER_STAY_UNIT, MAX_STAY_UNITS)
    code = _buckets(stay["diagnosis_code"], CODE_BUCKETS)
    return [float(is_target), length, float(not known), _recency(discharge, cutoff), *code]


def _lab_features(lab: Row, cutoff: date | None, *, is_latest: bool) -> list[float]:
    value = _distance_from_ref_range(lab)
    values, seen = [0.0] * len(BIOMARKERS), [0.0] * len(BIOMARKERS)
    if value is not None:
        column = BIOMARKERS.index(lab["test_name"])
        values[column], seen[column] = value, 1.0
    latest = values if is_latest else [0.0] * len(BIOMARKERS)
    return [*values, *latest, *seen, float(value is None), _recency(lab["taken_at"], cutoff)]


def _drug_features(drug: Row, cutoff: date | None) -> list[float]:
    name = drug["drug"]
    buckets = _buckets(name.casefold() if name else name, DRUG_BUCKETS)
    return [float(not name), _recency(drug["start_date"], cutoff), *buckets]


def _distance_from_ref_range(lab: Row) -> float | None:
    """Half reference ranges above the middle of the biomarker's range; None for no usable value."""
    if lab["test_name"] not in REF_RANGES or lab["value"] is None or not math.isfinite(lab["value"]):
        return None
    low, high = REF_RANGES[lab["test_name"]]
    return _clipped((lab["value"] - (low + high) / 2) / ((high - low) / 2), MAX_REF_RANGES_AWAY)


def _latest_of_each_test(labs: list[Row]) -> set[str]:
    """Panel ids of the last usable value of each biomarker; `labs` are in order of time."""
    usable = {lab["test_name"]: lab["panel_id"] for lab in labs if _distance_from_ref_range(lab) is not None}
    return set(usable.values())


def _buckets(text: str | None, count: int) -> list[float]:
    """One-hot bucket of a text by a hash that is the same in every process; all zeros for no text."""
    chosen = zlib.crc32(text.encode("utf-8")) % count if text else None
    return [float(position == chosen) for position in range(count)]


def _years_between(start: date | None, end: date | None) -> float | None:
    return (end - start).days / DAYS_PER_YEAR if start is not None and end is not None else None


def _recency(day: date | None, cutoff: date | None) -> float:
    return _clipped(_years_between(day, cutoff) or 0.0, MAX_YEARS_AGO)


def _clipped(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
