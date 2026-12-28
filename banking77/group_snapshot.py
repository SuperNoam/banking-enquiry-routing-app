"""Keep the exact fit groups behind an evaluation, independent of later training."""
from __future__ import annotations

import hashlib
from functools import cached_property
from io import BytesIO
from pathlib import Path

import pandas as pd

from banking77.common import ROOT


class GroupSnapshot:
    """Read the files once. The same bytes determine the version and supply every lookup."""

    FILES = ("data/development/fit.csv", "results/clusters.csv",
             "results/clustering_results.csv", "results/clustering_shuffles.csv")

    def __init__(self, root=ROOT, *, evaluation=None):
        self.files = {}
        for name in self.FILES:
            path = Path(root) / name if evaluation is None else Path(evaluation) / "groups" / Path(name).name
            self.files[path.name] = path.read_bytes()
        hashes = [hashlib.sha256(data).digest() for data in self.files.values()]
        self.sha256 = hashlib.sha256(b"".join(hashes)).hexdigest()
        self.version = self.sha256[:16]

    def save(self, directory):
        folder = Path(directory) / "groups"
        folder.mkdir(exist_ok=False)
        for name, data in self.files.items():
            with (folder / name).open("xb") as stream:
                stream.write(data)

    @classmethod
    def load(cls, directory, plan):
        snapshot = cls(evaluation=directory)
        if snapshot.sha256 != plan["group_snapshot_sha256"]:
            raise ValueError("Saved group files do not match the evaluation plan.")
        return snapshot

    @cached_property
    def fit(self):
        rows = pd.read_csv(BytesIO(self.files["fit.csv"]), keep_default_na=False)
        if (not rows.split.eq("fit").all() or not rows.source_id.str.fullmatch(r"train_\d+").all()
                or not rows.source_id.is_unique):
            raise ValueError("Expected unique training IDs from the fit subset.")
        return rows

    def _versioned(self, name):
        rows = pd.read_csv(BytesIO(self.files[name]), keep_default_na=False)
        seed = rows.seed.astype(str) if "seed" in rows else "0"
        expected = rows.method + "_k" + rows.k.astype(str) + "_seed" + seed
        if not rows.run_id.eq(expected).all():
            raise ValueError(f"Invalid grouping run in {name}.")
        rows["run_id"] = rows.run_id + "@" + self.version
        return rows

    @cached_property
    def assignments(self):
        rows = self._versioned("clusters.csv")
        labels = self.fit.set_index("source_id").category
        if (not rows.split.eq("fit").all() or not rows.source_id.map(labels).eq(rows.category).all()
                or rows.duplicated(["run_id", "source_id"]).any()
                or not rows.groupby("run_id").size().eq(len(labels)).all()
                or not rows.cluster_id.between(0, rows.k - 1).all()):
            raise ValueError("Assignments must cover the fit rows exactly once per run.")
        return rows

    @cached_property
    def quality(self):
        return self._versioned("clustering_results.csv")

    @cached_property
    def shuffles(self):
        return self._versioned("clustering_shuffles.csv")

    def run(self, run_id):
        """Resolve old unversioned IDs only within this snapshot's evaluation."""
        if "@" not in run_id:
            run_id = f"{run_id}@{self.version}"
        rows = self.assignments[self.assignments.run_id.eq(run_id)]
        if rows.empty:
            raise ValueError(f"Unknown group run {run_id} in snapshot {self.version}.")
        return rows
