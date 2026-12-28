"""Verify that changing official test labels leaves all development decisions frozen."""

from hashlib import sha256
import shutil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from banking77.common import ROOT, digest, read_json
from banking77.analysis.tools import AnalysisTools
from banking77.group_snapshot import GroupSnapshot
import train_evaluate


def test_changing_official_test_labels_preserves_fitted_models_and_development_results(tmp_path, monkeypatch):
    config = read_json(ROOT / "config/config.json")
    labels = config["category_order"]
    development = pd.read_csv(ROOT / "data/development.csv")
    official = pd.read_csv(ROOT / "data/official_test.csv")
    test_labels = pd.read_csv(ROOT / "banking_data/test.csv")
    replacement = dict(zip(labels, labels[1:] + labels[:1]))
    changed = test_labels.copy()
    changed["category"] = changed.category.map(replacement).fillna(changed.category)
    vectors = np.load(ROOT / "artifacts/development_embeddings.npy", allow_pickle=False)
    development_features = dict(zip(development.text, vectors))
    test_features = np.random.default_rng(42).normal(size=(len(official), vectors.shape[1])).astype(vectors.dtype)
    test_features /= np.linalg.norm(test_features, axis=1, keepdims=True)
    test_by_text = dict(zip(official.text, test_features))

    def frozen_features(texts, root):
        features = development_features if len(texts) == len(development) else test_by_text
        return np.stack([features[text] for text in texts])

    monkeypatch.setattr(train_evaluate, "encode", frozen_features)
    run_roots = [tmp_path / "original_labels", tmp_path / "changed_labels"]
    with threadpool_limits(limits=2):
        for run_root, test_rows in zip(run_roots, [test_labels, changed]):
            run_root.mkdir()
            (run_root / "banking_data").mkdir()
            (run_root / "config").mkdir()
            for name in ("config/config.json", "config/intents.json", "banking_data/train.csv"):
                shutil.copyfile(ROOT / name, run_root / name)
            test_rows.to_csv(run_root / "banking_data/test.csv", index=False, lineterminator="\n")
            train_evaluate.train(run_root)

    first, second = run_roots
    assert read_json(first / "config/config.json") == read_json(second / "config/config.json")
    for artifact in ("classifiers.joblib", "clustering.joblib", "pca.joblib", "development_embeddings.npy"):
        assert digest(first / "artifacts" / artifact) == digest(second / "artifacts" / artifact)
    assert read_json(first / "artifacts/freeze_manifest.json") == read_json(second / "artifacts/freeze_manifest.json")
    for directory in ("data/development", "results/development"):
        files = [file.relative_to(first) for file in (first / directory).rglob("*") if file.is_file()]
        assert files
        assert all(digest(first / file) == digest(second / file) for file in files)
    for artifact in ("data/development.csv", "data/development_summary.json", "results/selection_results.csv",
                     "results/clusters.csv", "results/clustering_results.csv", "results/clustering_shuffles.csv"):
        assert digest(first / artifact) == digest(second / artifact)

    before = pd.read_csv(first / "results/predictions.csv").query("split == 'test'")
    after = pd.read_csv(second / "results/predictions.csv").query("split == 'test'")
    assert len(before) == len(official) * len(config["model_ids"])
    assert before.source_id.equals(after.source_id)
    assert before.predicted_intent.equals(after.predicted_intent)
    assert before.true_intent.ne(after.true_intent).all()
    assert not before.log_loss.equals(after.log_loss)


def test_original_group_reference_survives_retraining_and_label_permutation(tmp_path):
    """Reproduce group-03 even when a refit assigns a different number to the same component."""
    evaluation = tmp_path / "submission"
    shutil.copytree(ROOT / "submission/groups", evaluation / "groups")
    plan = read_json(ROOT / "submission/agent_tests.json")
    trace = next(t for t in pd.read_json(ROOT / "submission/agent_traces.jsonl", lines=True).itertuples()
                 if t.case_id == "group-03")
    call = trace.calls[0]
    original = call["result"]["data"]
    assert original["run_id"] == "gmm_k6_seed0" and original["cluster_id"] == 0

    # Actually refit PCA and all 18 runs on the frozen fit vectors in a temporary directory.
    cfg = read_json(ROOT / "config/config.json")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "data/development").mkdir(parents=True)
    shutil.copyfile(ROOT / "data/development/fit.csv", tmp_path / "data/development/fit.csv")
    fit = pd.read_csv(tmp_path / "data/development/fit.csv")
    dev = pd.read_csv(ROOT / "data/development.csv")
    vectors = np.load(ROOT / "artifacts/development_embeddings.npy", allow_pickle=False)
    y = fit.category.map({label: i for i, label in enumerate(cfg["category_order"])}).to_numpy()
    with threadpool_limits(limits=2):
        train_evaluate.fit_groups(tmp_path, vectors[dev.split.eq("fit")], fit, y, cfg["clustering"])

    # Make the label swap deterministic on machines whose refit preserves group numbers.
    path = tmp_path / "results/clusters.csv"
    assignments = pd.read_csv(path)
    mask = assignments.run_id.eq(original["run_id"])
    before = GroupSnapshot(tmp_path)
    assignments.loc[mask, "cluster_id"] = assignments.loc[mask, "cluster_id"].replace({0: 5, 5: 0})
    assignments.to_csv(path, index=False, lineterminator="\n")
    after = GroupSnapshot(tmp_path)
    assert before.version != after.version
    run = after.run(original["run_id"])
    previous = before.run(original["run_id"])
    assert set(previous[previous.cluster_id.eq(0)].source_id) == set(run[run.cluster_id.eq(5)].source_id)

    archived = GroupSnapshot.load(evaluation, plan)
    saved = archived.run(original["run_id"])
    members = saved[saved.cluster_id.eq(original["cluster_id"])]
    # Digest of all sorted source IDs in group-03 from submission commit 445f1a5.
    assert sha256("\n".join(sorted(members.source_id)).encode()).hexdigest() == (
        "c75e2cf913ef948676e13a7dda504514fcfabc1b817dc317b4f2b23c504c1740")
    result = AnalysisTools(groups=archived).get_cluster(**call["arguments"])
    assert result["size"] == 275 and result["category_counts"]["card_arrival"] == 104
    assert result["run_id"] == f"gmm_k6_seed0@{archived.version}"
    assert result["run_id"] != run.run_id.iloc[0]
