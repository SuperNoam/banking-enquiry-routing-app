# Customer-Enquiry Routing App

Foundations of Data Science, Option A. Continued from starter commit `58937af`;
the original 12 intents, source IDs and development split assignments are retained.
Checkpoint 3 connects the analysis-agent screen to the API controller and five
validated tools. The five-screen workspace also includes routing, saved-result
inspection and CSV exports. Live agent evaluation and the written report are pending.

## Install and reproduce

Python 3.12 is required. Create and activate a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python download_models.py
python -m pytest checks
python -m streamlit run app.py
```

The app loads the submitted models and results at startup. To regenerate the
statistical artifacts separately, run:

```bash
python train_evaluate.py --config config.json
```

Saved classifiers and results are included. Download the fixed MiniLM encoder
once (about 90 MB). Its model ID and immutable revision are in `config.json`;
`download_models.py` retrieves the required files. Encoder weights/caches are
ignored by Git. MiniLM is the fixed feature encoder for classification. The
analysis agent uses the configured OpenAI API.

## Data and attribution

The supplied `banking_data/train.csv` and `test.csv` are the original starter
snapshot of PolyAI BANKING77. Training has 10,003 rows; test has 3,080 rows across
77 labels. The 12 supported labels are in [intents.json](intents.json).
Source: <https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data>.
Dataset license: **CC BY 4.0**, included in [banking_data/LICENSE](banking_data/LICENSE).
Cite Casanueva et al. (2020),
[*Efficient Intent Detection with Dual Sentence Encoders*](https://arxiv.org/abs/2003.04807).
See [THIRD_PARTY.md](THIRD_PARTY.md).

To download official files alongside the included snapshot:

```bash
python -c "import urllib.request,pathlib; p=pathlib.Path('banking_data'); p.mkdir(exist_ok=True); [urllib.request.urlretrieve('https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'+n,str(p/('downloaded_'+n))) for n in ['train.csv','test.csv']]"
```

The starter files use LF newlines; official bytes may use CRLF. Original texts
and labels are retained. Local SHA256 values and CSV line numbers are saved
per row. Source IDs use zero-based original row indexes (`train_00000`).

## Statistical deliverables

- [Data audit](data/development_summary.json), [development rows](data/development.csv),
  [official test rows](data/official_test.csv), [exclusions](data/excluded.csv).
- [Settings](config.json), [freeze manifest](artifacts/freeze_manifest.json),
  [classifiers](artifacts/classifiers.joblib), [PCA](artifacts/pca.joblib),
  [group models](artifacts/clustering.joblib).
- [Six selection losses](results/selection_results.csv), [scores](results/metrics.csv),
  [predictions](results/predictions.csv), [per-category scores](results/per_category.csv),
  [confusion counts](results/confusion.csv), [test mistakes](results/test_mistakes.csv).
- [Confidence and review](results/calibration.csv), [bootstrap](results/bootstrap.csv),
  [bootstrap samples](results/bootstrap_samples.csv).
- [All group assignments](results/clusters.csv), [group quality](results/clustering_results.csv),
  [shuffled MI](results/clustering_shuffles.csv), [default](results/grouping_default.json).
- [Checkpoint 1 and commit commands](docs/milestone-01.txt).

## Application screens

- **Data overview** filters development messages by subset and category, with
  counts, text-length distributions, source references and a CSV download.
- **Route an enquiry** applies the saved Route model, temperature and review
  rule. It displays the top three categories, all 12 probabilities, confidence,
  status and model/run references, and exports the submitted text and result.
- **Explore request groups** browses all six seed-0 method/count settings,
  group sizes, category counts and up to five ranked representatives. Its
  quality panel includes ARI, entropy, MI and the 100 shuffled MI values.
  The MI histogram uses a labelled logarithmic axis to show the shuffled
  distribution and the much larger observed MI together.
- **Compare models** shows all four models on all four subsets, including
  per-category scores, confusion counts, actual mistakes, selection results,
  original/adjusted reliability, frozen review outcomes and the fixed paired
  bootstrap. Downloads carry the selected model, subset and run references.
- **Ask the analysis agent** accepts questions about development data or saved
  model results. It shows the answer or error, source and result-run IDs, and an
  expandable trace of tool requests and outputs.

Source examples are displayed as data. Routing validation clears an earlier
result when a subsequent submission fails. Missing encoder files produce an
actionable error; the saved-result screens can still be used.

Official test results appear in Compare models. The agent reads the saved fit,
selection and calibration partitions. `calibration.csv` has `kind=confidence_bin`,
`threshold_trial` or `saved_rule`. Undefined values are empty CSV cells/JSON null.
Zero-denominator precision/recall/F1 are 0. Actual losses use stable log-softmax.

## API analysis agent

When you are ready for live use, copy `.env.example` to `.env` if needed and set
`OPENAI_API_KEY` locally. Keep `.env` out of Git. Ask is enabled after the app
finds the key. The adapter uses Chat Completions with the tool-capable model named
by `OPENAI_MODEL`. The default is `gpt-6-luna`, with reasoning disabled for tool
calling on this endpoint. If your `.env` still specifies `gpt-4.1-mini`, update
`OPENAI_MODEL` before its scheduled retirement. The app sends the submitted
question and relevant tool outputs to the configured API when you press Ask.
[GPT-6 Luna documentation](https://developers.openai.com/api/docs/models/gpt-6-luna)
[OpenAI model deprecations](https://developers.openai.com/api/docs/deprecations)

The [tool registry](tools.py) validates inputs and reads only development
partitions. The [prompt](prompts/analysis_agent.txt) and real project settings
start each question. The [controller](agent.py) permits at most 16 model replies,
12 tool requests and two correction attempts, and records each request and its
result. The [API adapter](llm_client.py) passes results back with their call IDs.
[OpenAI function-calling guide](https://developers.openai.com/api/docs/guides/function-calling)

For the project demonstration, ask this in the app after setting the key.

> On selection data, which recorded/predicted category pair has the most mistakes for the chosen classifier? Show three of those enquiries.

Expand **Tool calls and results** to inspect the metrics request and the example
request that follows it. If fewer than three enquiries match, the answer should
show the available examples. **Download trace** saves the question, answer and
evidence. The app also appends its traces to `results/runtime_traces.jsonl`,
which Git ignores.

## Agent evaluation

The [evaluation plan](agent_tests.json) contains 12 questions, expected facts
and explicit grading conditions derived from saved data. Four questions repeat
three times each. The others run once, for 20 separate conversations.

```bash
python evaluate_agent.py
```

This checks the plan and references offline. Regenerate the plan with
`python evaluate_agent.py --write-plan` if the statistical artifacts change.
When ready to use your API key, run the evaluation yourself.

```bash
python evaluate_agent.py --live
```

The runner prints a fresh directory under `work/agent_evaluation/` and writes
the plan, `agent_traces.jsonl` and `agent_results.csv` there. Inspect every answer
and its calls against the saved reference and pass conditions. Accept any valid
tool sequence that meets the conditions. For the worked question, check that
the example call follows the metrics result and uses the recorded/predicted
pair, subset and model from that result.

The runner records controller errors and missing required evidence as failures.
Other outcomes are `pending_review`. In a CSV editor, fill in `pass_fail` with
`pass` or `fail` and add a reason in `review_notes` for every failure. Preserve
the other cells and compare repetitions of the same question. Verify the reviewed
files using the path printed by the runner.

```bash
python evaluate_agent.py --check-results "work/agent_evaluation/<run-directory>"
```

Review the recorded question and result text before adding the evaluation files
to the final submission. The work directory stays local during evaluation.
Live execution and grading are pending. See [checkpoint 3 verification](docs/milestone-03.txt).

## Current validation

The Windows checks exercise the statistical outputs, interface and exports,
agent validation, provider message handling with mocked HTTP, and the evaluation
runner with scripted replies. A test changes official test labels in temporary
copies and verifies that fitted artifacts and development results stay identical.
The real-inference check runs when the pinned encoder is available.

Route uses encoder C=10, T=0.673121, threshold 0.5. Official test accuracy is
95.833%. A delivery enquiry phrased as "My payment card still has not arrived."
was misclassified as a declined card payment during routing checks. Review
status follows the saved confidence rule, so a confident mistake can still be
accepted automatically. See [checkpoint 2 verification](docs/milestone-02.txt).
