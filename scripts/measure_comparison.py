"""Time the model-03 task through Streamlit controls, without calling an LLM."""
from io import BytesIO
import json
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from banking77.common import ROOT, read_json
from banking77.data import load_intents


def measure():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    names = load_intents()["label_to_display"]
    labels = {name: label for label, name in names.items()}
    downloads = {}
    original = st.download_button

    def capture(label, data, **kwargs):
        downloads[kwargs["key"]] = data
        return original(label, data, **kwargs)

    start = perf_counter()
    cpu_start = process_time()
    with patch.object(st, "download_button", capture):
        app.sidebar.radio(key="screen").set_value("Compare models").run()
        app.selectbox(key="compare_model").set_value("route")
        app.selectbox(key="compare_split").set_value("selection")
        downloads.clear()
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts:
            app.run()
        if app.error or app.exception:
            raise RuntimeError(str((list(app.error), list(app.exception))))
        matrix = next(call.args[0].data[0] for call in charts.call_args_list
                      if call.args[0].data[0].type == "heatmap")
    counts = np.array(matrix.z, dtype=int)
    total = int(counts.sum())
    np.fill_diagonal(counts, -1)
    row, column = np.unravel_index(counts.argmax(), counts.shape)
    recorded = labels[matrix.y[row]]
    predicted = labels[matrix.x[column]]
    export = downloads["predictions_download"]
    frame = pd.read_csv(BytesIO(export))
    rows = frame[frame.true_intent.eq(recorded) & frame.predicted_intent.eq(predicted)]
    examples = rows[["source_id", "text"]].head(3).to_dict("records")
    seconds = perf_counter() - start
    cpu = process_time() - cpu_start

    cases = read_json(ROOT / "submission/agent_tests.json")["cases"]
    ref = next(case["reference"] for case in cases if case["id"] == "model-03")
    pair = next(item for item in ref["valid_pairs"]
                if (item["true_intent"], item["predicted_intent"]) == (recorded, predicted))
    assert total == len(frame) == ref["n"]
    assert frame.run_id.eq(ref["run_id"]).all()
    assert int(counts.max()) == len(rows) == ref["largest_mistake_count"]
    assert examples == [{k: item[k] for k in ("source_id", "text")} for item in pair["sample_examples"]]
    return {"seconds": round(seconds, 4), "process_cpu_seconds": round(cpu, 4),
            "export_bytes": len(export), "run_id": ref["run_id"], "n": total,
            "true_intent": recorded, "predicted_intent": predicted,
            "count": len(rows), "examples": examples}


if __name__ == "__main__":
    print(json.dumps([measure() for _ in range(3)], indent=2))
