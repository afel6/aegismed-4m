"""The per-clinic graph neural network for 30-day readmission, and its file.

A heterogeneous graph network (HeteroConv with SAGEConv) over the subgraphs of src/rdl/graph.py: one set of
weights per table and per kind of link, two rounds of messages summed over the linked rows, a score read off
the admission's node.
Scores lie between 0 and 1; training weighs the rare class up, so they rank patients and are not calibrated
frequencies.
"""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from src.core.errors import AegisError
from src.rdl.graph import EDGE_TYPES, NODE_DIMS, Row, Rows, build_graph

HIDDEN = 32
ROUNDS = 2
HIGH_RISK = 0.5  # a score of at least this is a High risk
UNUSABLE = "The readmission model of this clinic cannot be used."
MISSING = "The readmission model of this clinic has not been trained yet."


class ModelFileError(AegisError):
    """A model file is damaged, holds something else or belongs to another clinic (HTTP 500)."""


class ReadmissionGNN(nn.Module):
    """One logit per target admission of a graph from `build_graph`."""

    def __init__(self) -> None:
        super().__init__()
        self.encoders = nn.ModuleDict({name: nn.Linear(width, HIDDEN) for name, width in NODE_DIMS.items()})
        self.rounds = nn.ModuleList(
            HeteroConv(
                {edge: SAGEConv((HIDDEN, HIDDEN), HIDDEN, aggr="sum") for edge in EDGE_TYPES}, aggr="sum"
            )
            for _ in range(ROUNDS)
        )
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, graph: HeteroData) -> torch.Tensor:
        nodes = {name: encode(graph[name].x).relu() for name, encode in self.encoders.items()}
        for messages in self.rounds:
            received = messages(nodes, graph.edge_index_dict)
            nodes = {name: nodes[name] + received[name].relu() for name in nodes}
        return self.head(nodes["admission"][graph["admission"].target]).squeeze(-1)


@dataclass(frozen=True)
class TrainedModel:
    """One clinic's network and the seed it was trained with."""

    tenant_id: str
    seed: int
    net: ReadmissionGNN

    def scores(self, rows: Rows, admissions: Sequence[Row]) -> list[float]:
        """The readmission score of each admission, from what is known at its discharge."""
        self.net.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self.net(build_graph(rows, admissions))).tolist()
        if not all(math.isfinite(score) for score in scores):
            raise ModelFileError(UNUSABLE)
        return scores


def model_path(models_dir: Path, tenant_id: str) -> Path:
    return Path(models_dir) / f"rdl_{tenant_id}.pt"


def save_model(model: TrainedModel, models_dir: Path) -> Path:
    """Writes the clinic's file, replacing an earlier one in one step."""
    path = model_path(models_dir, model.tenant_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f"{path.stem}.{os.getpid()}.tmp.pt")
    content = {"tenant_id": model.tenant_id, "seed": model.seed, "state": model.net.state_dict()}
    try:
        torch.save(content, unfinished)
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def load_model(models_dir: Path, tenant_id: str) -> TrainedModel:
    """The clinic's model; FileNotFoundError without a file, ModelFileError for one that is not its own."""
    path = model_path(models_dir, tenant_id)
    if not path.exists():
        raise FileNotFoundError(MISSING)
    try:
        return _trained_model(torch.load(path, map_location="cpu", weights_only=True), tenant_id)
    except ModelFileError:
        raise
    except Exception as error:  # a damaged file can make the reader raise nearly anything
        raise ModelFileError(UNUSABLE) from error


def _trained_model(content: Any, tenant_id: str) -> TrainedModel:
    if not isinstance(content, dict) or set(content) != {"tenant_id", "seed", "state"}:
        raise ModelFileError(UNUSABLE)
    if content["tenant_id"] != tenant_id or not isinstance(content["seed"], int):
        raise ModelFileError(UNUSABLE)
    net = ReadmissionGNN()
    net.load_state_dict(content["state"])
    return TrainedModel(tenant_id, content["seed"], net)
