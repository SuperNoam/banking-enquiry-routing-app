"""Verify that changing official test labels leaves all development decisions frozen."""

import shutil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from banking77.common import ROOT, digest, read_json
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
