"""Exercise the Streamlit entry point, saved-result selectors and CSV exports."""
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from streamlit.testing.v1 import AppTest

from banking77 import models
from banking77.app_data import csv_bytes, representatives, route_export, threshold_table
from banking77.common import ROOT, digest, read_json
from banking77.models import Router


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("The interface must load saved models without fitting")

    for model in [LogisticRegression, PCA, KMeans, GaussianMixture]:
        monkeypatch.setattr(model, "fit", fail)


@pytest.fixture
def downloads(monkeypatch):
    frames = {}
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        frames[kwargs["key"]] = pd.read_csv(BytesIO(data))
        return original(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    return frames


@pytest.fixture
def app():
    return AppTest.from_file(ROOT / "app.py", default_timeout=30).run()


def test_startup_prepares_and_reuses_router_and_agent_settings(monkeypatch):
    encoder_loads = []
    monkeypatch.setattr(models, "load_encoder", encoder_loads.append)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not app.exception and not app.error and not app.warning
    tools = app.session_state.analysis_tools
    router = tools.router
    assert isinstance(router, Router) and router.config["chosen_method"] in router.bundle
    assert encoder_loads == [str(ROOT)]
    assert tools.settings["route_model_id"] == router.config["route_model_id"]
    assert list(tools.settings["categories"]) == router.labels
    assert tools.settings["development_subsets"] == ["fit", "selection", "calibration"]
    assert len(tools.registry) == 5

    app.sidebar.radio(key="screen").set_value("Route an enquiry").run()
    app.sidebar.radio(key="screen").set_value("Ask the analysis agent").run()
    assert not app.exception and not app.error
    assert app.session_state.analysis_tools is tools
    assert tools.get_router() is router
    assert encoder_loads == [str(ROOT)]


def test_missing_encoder_at_startup_keeps_saved_results_available(monkeypatch):
    def unavailable(root):
        raise FileNotFoundError("MiniLM is missing. Run: python -m scripts.download_models")

    monkeypatch.setattr(models, "load_encoder", unavailable)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not app.exception and not app.error
    assert "scripts.download_models" in app.warning[0].value
    assert app.title[0].value == "Data overview"
    app.sidebar.radio(key="screen").set_value("Compare models").run()
    assert not app.exception and not app.error
    assert app.title[0].value == "Compare models"


@pytest.mark.parametrize("screen", [
    "Data overview", "Route an enquiry", "Explore request groups", "Compare models",
    "Ask the analysis agent",
])
def test_all_screens_open_without_fitting(app, screen):
    app.sidebar.radio(key="screen").set_value(screen).run()
    assert not app.exception
    assert not app.error
    assert app.title[0].value == screen


@pytest.mark.parametrize("split", ["fit", "selection", "calibration"])
def test_data_filter_and_download_agree(app, downloads, split):
    category = "card_arrival"
    app.selectbox(key="data_split").set_value(split)
    app.selectbox(key="data_category").set_value(category).run()
    assert not app.exception
    source = pd.read_csv(ROOT / f"data/development/{split}.csv")
    expected = source[source.category.eq(category)].reset_index(drop=True)
    pd.testing.assert_frame_equal(downloads["data_download"], expected)
    shown = next(element.value for element in app.dataframe if "source_id" in element.value)
    assert shown.source_id.tolist() == expected.source_id.tolist()
    assert shown.text.tolist() == expected.text.tolist()
    assert app.metric[0].value == f"{len(expected):,}"


@pytest.mark.parametrize("method", ["frequency", "tfidf", "encoder", "route"])
@pytest.mark.parametrize("split", ["fit", "selection", "calibration", "test"])
def test_model_subset_scores_and_exports(app, downloads, method, split):
    cfg = read_json(ROOT / "config/config.json")
    app.sidebar.radio(key="screen").set_value("Compare models").run()
    app.selectbox(key="compare_model").set_value(method)
    app.selectbox(key="compare_split").set_value(split).run()
    assert not app.exception
    assert not app.error
    metrics = pd.read_csv(ROOT / "results/metrics.csv")
    expected = metrics[metrics.model_id.eq(cfg["model_ids"][method]) & metrics.split.eq(split)]
    pd.testing.assert_frame_equal(downloads["scores_download"], expected.reset_index(drop=True))
    row = expected.iloc[0]
    displayed = {metric.label: metric.value for metric in app.metric}
    assert displayed["Accuracy"] == f"{row.accuracy:.2%}"
    assert displayed["Mean log-loss"] == f"{row.mean_log_loss:.6f}"
    predictions = downloads["predictions_download"]
    assert len(predictions) == row.n
    if split == "test":
        source = pd.read_csv(ROOT / "data/official_test.csv")
        assert predictions.source_id.tolist() == source.source_id.tolist()
        assert predictions.true_intent.tolist() == source.category.tolist()
    else:
        saved = pd.read_csv(ROOT / f"results/development/{split}/predictions.csv")
        expected_predictions = saved[saved.model_id.eq(row.model_id)].reset_index(drop=True)
        pd.testing.assert_frame_equal(predictions, expected_predictions)
    assert predictions.model_id.eq(row.model_id).all() and predictions.split.eq(split).all()
    assert downloads["confusion_download"]["count"].sum() == row.n
    mistakes = downloads["mistakes_download"]
    assert len(mistakes) <= 10
    assert mistakes.true_intent.ne(mistakes.predicted_intent).all()
    assert downloads["bins_download"].groupby("model_id").size().eq(10).all()
    assert downloads["bins_download"].split.eq(split).all()
    assert downloads["evidence_download"].split.eq("calibration").all()
    assert downloads["bootstrap_download"].iloc[0].n == 480


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
@pytest.mark.parametrize("k", [6, 12, 18])
def test_group_representatives_are_ranked_members(app, downloads, method, k):
    app.sidebar.radio(key="screen").set_value("Explore request groups").run()
    app.selectbox(key="group_method").set_value(method)
    app.selectbox(key="group_k").set_value(k).run()
    app.selectbox(key="group_id").set_value(k - 1).run()
    assert not app.exception
    assignments = pd.read_csv(ROOT / "results/clusters.csv")
    selected = assignments[assignments.method.eq(method) & assignments.k.eq(k)
                           & assignments.seed.eq(0) & assignments.cluster_id.eq(k - 1)]
    expected = selected.sort_values(["representative_score", "source_id"], ascending=[False, True]).head(5)
    shown = downloads["reps_download"]
    assert shown.source_id.tolist() == expected.source_id.tolist()
    fit = pd.read_csv(ROOT / "data/development/fit.csv").set_index("source_id")
    assert shown.text.tolist() == fit.loc[shown.source_id, "text"].tolist()
    assert len(downloads["shuffles_download"]) == 100
    histogram = json.loads(app.get("plotly_chart")[-1].proto.spec)
    assert histogram["data"][0]["type"] == "bar"
    assert sum(histogram["data"][0]["y"]) == 100
    assert downloads["assignments_download"].seed.eq(0).all()
    assert downloads["assignments_download"].k.eq(k).all()
    run_id = f"{method}_k{k}_seed0@{app.session_state.analysis_tools.groups.version}"
    assert any(run_id in caption.value for caption in app.caption)
    for key in ("assignments_download", "reps_download", "shuffles_download"):
        assert downloads[key].run_id.eq(run_id).all()
    assert run_id in downloads["quality_download"].run_id.values


def test_manager_can_open_original_group_after_refit(app, downloads):
    app.sidebar.radio(key="screen").set_value("Explore request groups").run()
    app.radio(key="group_source").set_value("Submitted evaluation")
    app.selectbox(key="group_method").set_value("gmm")
    app.selectbox(key="group_k").set_value(6).run()
    assert not app.exception and not app.error
    plan = read_json(ROOT / "submission/agent_tests.json")
    run_id = next(case["reference"]["run_id"] for case in plan["cases"] if case["id"] == "group-03")
    assert any(run_id in caption.value for caption in app.caption)
    run = downloads["assignments_download"]
    assert run.run_id.eq(run_id).all()
    selected = run[run.cluster_id.eq(0)]
    assert len(selected) == 275 and selected.category.eq("card_arrival").sum() == 104


def test_representatives_handle_small_and_empty_groups():
    fit = pd.DataFrame({"source_id": ["a", "b"], "text": ["A", "B"],
                        "source_file": ["train.csv"] * 2, "source_csv_line": [2, 3]})
    assignments = pd.DataFrame({"source_id": ["a", "b"], "method": ["gmm"] * 2,
                                "k": [6] * 2, "seed": [0] * 2, "cluster_id": [0] * 2,
                                "representative_score": [.5, .9]})
    assert representatives(fit, assignments, "gmm", 6, 0).source_id.tolist() == ["b", "a"]
    assert representatives(fit, assignments, "gmm", 6, 1).empty


def test_review_all_and_undefined_error():
    frame = pd.DataFrame({"kind": ["threshold_trial"], "split": ["calibration"],
                          "model_id": ["route"], "threshold": [.9], "n": [10],
                          "accepted": [0], "wrong_accepted": [0], "coverage": [0],
                          "error": [np.nan], "run_id": ["run"]})
    result = threshold_table(frame, "calibration", "route", None)
    assert not result.saved_rule.any()
    assert not result.qualifies.any()
    assert pd.isna(result.iloc[0].error)


def test_csv_preserves_enquiry_text_and_probability_fields():
    cfg = read_json(ROOT / "config/config.json")
    labels = cfg["category_order"]
    result = {"text": 'My card, "please"\nWhere is it? café', "subset": "new_enquiry",
              "model_id": cfg["route_model_id"], "run_id": cfg["run_id"],
              "suggested_category": labels[0], "confidence": .75,
              "temperature": cfg["temperature"], "review_threshold": .5,
              "review_rule": "automatic if confidence >= 0.5", "status": "automatic route",
              "probabilities": {label: (.75 if index == 0 else .25 / 11)
                                for index, label in enumerate(labels)},
              "top_three": [{"category": label, "probability": .75 if index == 0 else .25 / 11}
                            for index, label in enumerate(labels[:3])]}
    restored = pd.read_csv(BytesIO(csv_bytes(route_export(result)))).iloc[0]
    assert restored.text == result["text"]
    assert restored.model_id == result["model_id"]
    assert restored.temperature == pytest.approx(result["temperature"])
    assert sum(restored[f"p__{label}"] for label in labels) == pytest.approx(1)
    assert restored.top_1_category == result["suggested_category"]


@pytest.mark.skipif(not (ROOT / "artifacts/encoder/model.safetensors").exists(),
                    reason="Download the pinned MiniLM encoder to run inference checks")
def test_real_routing_and_invalid_input_clears_previous_result(app, downloads):
    hashes = {name: digest(ROOT / name) for name in ["config/config.json", "artifacts/classifiers.joblib"]}
    app.sidebar.radio(key="screen").set_value("Route an enquiry").run()
    app.text_area(key="route_text").set_value("My card has not arrived")
    app.button[0].click().run(timeout=60)
    assert not app.exception
    assert not app.error
    result = downloads["route_download"].iloc[0]
    assert result.suggested_category == "card_arrival"
    assert result.status in ["automatic route", "needs human review"]
    probabilities = result.filter(like="p__").to_numpy(dtype=float)
    assert len(probabilities) == 12
    assert probabilities.sum() == pytest.approx(1)
    assert result.confidence == pytest.approx(probabilities.max())
    assert len(app.dataframe[0].value) == 12
    app.text_area(key="route_text").set_value(" \n ")
    app.button[0].click().run()
    assert app.error[0].value == "Enter a nonempty enquiry"
    assert "route_result" not in app.session_state
    assert not app.success
    assert hashes == {name: digest(ROOT / name) for name in hashes}


@pytest.mark.skipif(not (ROOT / "artifacts/encoder/model.safetensors").exists(),
                    reason="Download the pinned MiniLM encoder to run inference checks")
def test_token_limit_is_shared_and_prevents_truncated_routes(app, monkeypatch):
    app.sidebar.radio(key="screen").set_value("Route an enquiry").run()
    tools = app.session_state.analysis_tools
    encoder = models.load_encoder(str(ROOT))
    assert encoder.max_seq_length == 256
    boundary = "card " * 254
    assert len(encoder.tokenizer(boundary)["input_ids"]) == 256
    app.text_area(key="route_text").set_value(boundary)
    app.button[0].click().run(timeout=60)
    assert not app.error and "route_result" in app.session_state
    assert tools.invoke("predict_enquiry", {"text": boundary})["ok"]

    def forbid_encoding(*args, **kwargs):
        pytest.fail("An oversized message must be rejected before encoding")

    monkeypatch.setattr(encoder, "encode", forbid_encoding)
    for size, ending in [(257, "card"), (309, "Where is my card?"),
                         (329, "My card arrived. How do I unblock my PIN?")]:
        tail_size = len(encoder.tokenizer(ending)["input_ids"])
        text = "card " * (size - tail_size) + ending
        assert len(encoder.tokenizer(text, truncation=False)["input_ids"]) == size
        app.text_area(key="route_text").set_value(text)
        app.button[0].click().run()
        assert not app.exception and str(size) in app.error[0].value and "shorten" in app.error[0].value
        assert "route_result" not in app.session_state and not app.success and not app.get("download_button")
        result = tools.invoke("predict_enquiry", {"text": text})
        assert not result["ok"] and "data" not in result
        assert result["error"] == {"code": "ENQUIRY_TOO_LONG", "message": app.error[0].value}


def test_missing_encoder_is_visible(app, monkeypatch):
    def unavailable(self, text):
        raise FileNotFoundError("MiniLM is missing. Run: python -m scripts.download_models")

    monkeypatch.setattr(Router, "predict", unavailable)
    app.sidebar.radio(key="screen").set_value("Route an enquiry").run()
    app.text_area(key="route_text").set_value("Where is my card?")
    app.button[0].click().run()
    assert not app.exception
    assert "scripts.download_models" in app.error[0].value


def test_agent_screen_without_api_key(app, monkeypatch, tmp_path):
    from banking77.analysis import llm_client

    load_settings = llm_client.load_api_settings
    for key in ("LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(llm_client, "load_api_settings", lambda: load_settings(tmp_path))
    app.sidebar.radio(key="screen").set_value("Ask the analysis agent").run()
    assert app.button[0].disabled
    assert "GEMINI_API_KEY" in app.info[0].value
