"""Prepare BANKING77 development data and open official test only after freezing the models."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from banking77.common import ROOT, digest, read_json, save_csv, write_json

SPLIT_SEED = 42
DEVELOPMENT_SPLITS = ("fit", "selection", "calibration")


def load_intents(intents_path: str | Path = ROOT / "config/intents.json") -> dict:
    """Load the ordered labels, display names and definitions used by all screens."""
    data = read_json(intents_path)
    order = data["category_order"]
    intents = data["intents"]
    names = {item["label"]: item["display_name"] for item in intents}
    if len(order) != 12 or len(names) != 12 or len(intents) != 12 or set(order) != set(names):
        raise ValueError("intents.json must define the same 12 distinct categories in both lists.")
    if "card_arrival" not in order:
        raise ValueError("intents.json must include 'card_arrival' ('Card delivery').")
    data["label_to_display"] = names
    data["label_to_definition"] = {item["label"]: item["definition"] for item in intents}
    return data


def normalize_text(text: str) -> str:
    """Ignore case and repeated whitespace when identifying duplicate enquiries."""
    return " ".join(text.lower().split()) if isinstance(text, str) else ""


def make_dup_group_id(norm_text: str) -> str:
    """Retain the starter's deterministic duplicate-group identifiers."""
    return "grp_" + hashlib.sha1(norm_text.encode("utf-8")).hexdigest()[:12]


def _assign_stratified_group_splits(
    df_retained: pd.DataFrame, category_order: list[str], seed: int = SPLIT_SEED,
) -> pd.Series:
    """Shuffle groups within each category and fill the 70/15/15 row targets."""
    rng = np.random.default_rng(seed)
    assignments = {}
    for category in category_order:
        rows = df_retained[df_retained.category.eq(category)]
        sizes = rows.groupby("dup_group_id", sort=True).size()
        if len(sizes) < len(DEVELOPMENT_SPLITS):
            raise ValueError(f"Category '{category}' needs three distinct groups to populate all subsets.")

        target = max(1, round(0.15 * len(rows)))
        targets = {"fit": len(rows) - 2 * target, "selection": target, "calibration": target}
        counts = dict.fromkeys(DEVELOPMENT_SPLITS, 0)
        # Preserve the starter's group order, random sequence and tie-breaking order.
        for group_id, size in sizes.iloc[rng.permutation(len(sizes))].items():
            empty = [split for split in DEVELOPMENT_SPLITS if counts[split] == 0]
            if empty:
                split = empty[0]
            else:
                split = max(DEVELOPMENT_SPLITS, key=lambda name: targets[name] - counts[name])
            assignments[group_id] = split
            counts[split] += size

    return df_retained["dup_group_id"].map(assignments)


def source_rows(path, prefix, intents):
    """Assign file references before filtering so IDs always use the original row index."""
    df = pd.read_csv(path)
    df["raw_row_index"] = df.index
    df["source_id"] = [f"{prefix}_{i:05d}" for i in df.index]
    df["source_file"] = f"banking_data/{prefix}.csv"
    df["source_csv_line"] = df.raw_row_index + 2
    df["source_sha256"] = digest(path)
    df = df[df.category.isin(intents["category_order"])].copy()
    df["norm_text"] = df.text.map(normalize_text)
    df["dup_group_id"] = df.norm_text.map(make_dup_group_id)
    df["display_name"] = df.category.map(intents["label_to_display"])
    df["char_length"] = df.text.str.len()
    df["word_count"] = df.text.str.split().str.len()
    return df


def duplicate_counts(rows):
    """Count groups within exactly the supplied rows, using the original split keys."""
    sizes = rows.dup_group_id.value_counts()
    repeated = sizes[sizes > 1]
    return {
        "duplicate_groups_retained": len(repeated),
        "messages_in_duplicate_groups": int(repeated.sum()),
        "extra_duplicate_instances": int((repeated - 1).sum()),
    }


def prepare_development(root=ROOT):
    """Write the training audit and three development subsets without reading test data."""
    intents = load_intents(root / "config/intents.json")
    train = source_rows(root / "banking_data/train.csv", "train", intents)
    label_counts = train.groupby("dup_group_id").category.nunique()
    conflicts = label_counts[label_counts > 1].index
    excluded_mask = train.dup_group_id.isin(conflicts)
    excluded = train[excluded_mask].copy()
    retained = train[~excluded_mask].copy()
    retained["is_duplicate_group"] = retained.dup_group_id.duplicated(keep=False)
    retained["split"] = _assign_stratified_group_splits(retained, intents["category_order"])
    audit = {
        "seed": SPLIT_SEED,
        "training_file_sha256": train.source_sha256.iloc[0],
        "selected_train_rows": len(train),
        "retained_train_rows": len(retained),
        "conflicting_groups_excluded": len(conflicts),
        "conflicting_rows_excluded": len(excluded),
        "excluded_source_ids": excluded.source_id.tolist(),
        **duplicate_counts(retained),
        "counts": pd.crosstab(retained.category, retained.split).reindex(intents["category_order"]).to_dict(),
        "test_access": "Not read in preparation, model selection, calibration, or clustering",
    }
    write_json(root / "data/development_summary.json", audit)
    save_csv(root / "data/development.csv", retained)
    save_csv(root / "data/excluded.csv", excluded)
    for split in DEVELOPMENT_SPLITS:
        save_csv(root / f"data/development/{split}.csv", retained[retained.split.eq(split)])
    return retained, audit


def prepare_test(root=ROOT):
    if not (root / "artifacts/freeze_manifest.json").exists():
        raise RuntimeError("Freeze all fitted settings before opening official test")
    intents = load_intents(root / "config/intents.json")
    test = source_rows(root / "banking_data/test.csv", "test", intents)
    test["split"] = "test"
    test["is_duplicate_group"] = False
    save_csv(root / "data/official_test.csv", test)
    dev = pd.read_csv(root / "data/development.csv", usecols=["norm_text"])
    overlap = test.norm_text.isin(dev.norm_text)
    write_json(root / "results/test_overlap_audit.json", {
        "normalized_text_overlap_count": int(overlap.sum()),
        "source_ids": test.loc[overlap, "source_id"].tolist(),
        "action": "Official rows retained, no model/settings changes after inspection",
    })
    return test


if __name__ == "__main__":
    development, summary = prepare_development()
    print(f"Retained {len(development):,} training messages across the three development subsets.")
    print(pd.DataFrame(summary["counts"])[list(DEVELOPMENT_SPLITS)].to_string())
