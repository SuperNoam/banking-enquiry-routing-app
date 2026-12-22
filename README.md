# BANKING77 customer-enquiry routing app

Foundations of Data Science, Option A. The app routes enquiries across 12 banking
categories and lets a support manager inspect the evidence behind each result.

**Checkpoint 4 draft** · [Agent evaluation report](submission/agent_evaluation.pdf) ·
[AI development log](submission/ai_log.md) · [Agent evaluation plan](submission/agent_tests.json)

The [reviewed results](submission/agent_results.csv) cover 10 of 20 planned live
executions. Eight passed and two failed with HTTP 503. See the
[traces](submission/agent_traces.jsonl) and separate
[quota interruptions](submission/quota_interruptions.jsonl). The report compares
three model-03 answers (traces 8-10) with three
[automated Streamlit trials](submission/ui_comparison.json). Human completion
time was not measured. An [independent live answer](submission/worked_example.jsonl)
is excluded from the experiment. This branch contains the agent section only.
The [project report draft](https://github.com/SuperNoam/banking-enquiry-routing-app/blob/rafael-revision/submission/report.pdf)
is on `rafael-revision`.

The evaluation used the tools on `9d3feb4` and a local Gemini adapter that
retries HTTP 503 after one and three seconds. Token counts reflect returned
usage. The published tool validation fix was checked separately.

## Run the app

Install [Python 3.12](.python-version). From the repository root, create a
virtual environment, install the [pinned packages](requirements.txt), and
download the fixed MiniLM feature encoder once (about 90 MB). Then run the
offline checks and start Streamlit.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m scripts.download_models
& $python -m pytest checks
& $python -m streamlit run app.py
```

If you already have a Python 3.12 environment for this project, skip the
creation step and set `$python` to that environment's Python executable.

| Screen | What to inspect |
| --- | --- |
| Data overview | Filter development messages by subset and category. Check counts, lengths, source IDs and original text. |
| Route an enquiry | Enter a message. Inspect the top three labels, all 12 probabilities, confidence and review decision. Download the result. |
| Explore request groups | Browse K-means and Gaussian mixtures at 6, 12 or 18 groups. Check representatives, stability and agreement with the labels. |
| Compare models | Select a model and subset. Inspect errors, confusion counts, calibration, the review rule and the paired bootstrap. Export CSVs. |
| Ask the analysis agent | With a configured API key, ask a development-data question and inspect the answer, references and tool calls. |

The [app](app.py) loads saved results without training. Only **Ask** needs an API
key. The [checks](checks/) cover all five screens, exports, fitted statistics,
tool validation, mocked provider requests and the evaluation runner.

## Data and category choice

The repository includes the original [training file](banking_data/train.csv)
(10,003 rows) and [test file](banking_data/test.csv) (3,080 rows) from
[PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data).
See the [CC BY 4.0 licence](banking_data/LICENSE), [attribution](submission/THIRD_PARTY.md)
and [Casanueva et al. (2020)](https://arxiv.org/abs/2003.04807).

To download separate copies for comparison without overwriting the frozen data,
run these commands in PowerShell. Upstream line endings can differ from the
included LF snapshot.

```powershell
$base = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data'
New-Item -ItemType Directory -Force -Path work/banking_data
Invoke-WebRequest "$base/train.csv" -OutFile work/banking_data/train.csv
Invoke-WebRequest "$base/test.csv" -OutFile work/banking_data/test.csv
```

The [ordered labels and definitions](config/intents.json) preserve the starter selection
from commit `58937af`. The categories cover four queues a support manager can
assign to different teams. Counts below use only the training file.

| Support queue | Categories and training counts |
| --- | --- |
| Card logistics and activation | Card delivery (153), card linking (139), lost or stolen card (82) |
| Card payments and hardware | Card not working (112), declined card payment (153), PIN blocked (115) |
| Transfers and beneficiaries | Pending transfer (148), failed transfer (137), transfer not received (171) |
| Account access and ATM disputes | Passcode forgotten (105), identity verification failed (102), wrong ATM cash amount (180) |

Every category has examples in all three development subsets. The examples also
show why similar messages need separate labels. “Is my card frozen?”
(`train_01295`) concerns card functionality. “My card was declined”
(`train_05895`) concerns a payment. A pending transfer and a missing transfer
likewise require different follow-up. The report gives both source examples.

## Reproduce the statistical results

[Data preparation](banking77/data.py) assigns IDs from zero-based source rows before
filtering. Each retained row carries the original text, label, CSV line and file
hash. Duplicate groups stay together. The seed-42 split preserves 1,117 fit,
240 selection and 240 calibration messages. The 480 retained official test
messages are evaluated after the settings and fitted models are frozen.

Run the following **only to regenerate** the saved models, settings and results.

```powershell
python train_evaluate.py --config config/config.json
```

[Training and evaluation](train_evaluate.py) use the [classifiers](banking77/models.py)
and [clustering code](banking77/clustering.py). The saved Route model uses the encoder
with C=10, temperature 0.673121 and a 0.5 review threshold. It correctly routed
460 of 480 official test enquiries. High-confidence mistakes can still pass
the review rule. The report examines three actual errors.

| Evidence | Saved files |
| --- | --- |
| Preparation | [Audit](data/development_summary.json), [development](data/development.csv), [exclusions](data/excluded.csv), [official test](data/official_test.csv), [overlap](results/test_overlap_audit.json) |
| Frozen run | [Settings and encoder revision](config/config.json), [manifest](artifacts/freeze_manifest.json), [fitted classifiers](artifacts/classifiers.joblib), [embeddings](artifacts/development_embeddings.npy), [PCA](artifacts/pca.joblib), [group models](artifacts/clustering.joblib) |
| Model comparison | [Selection](results/selection_results.csv), [metrics](results/metrics.csv), [predictions](results/predictions.csv), [per-category scores](results/per_category.csv), [confusion counts](results/confusion.csv), [mistakes](results/test_mistakes.csv) |
| Confidence and uncertainty | [Calibration and review](results/calibration.csv), [paired bootstrap](results/bootstrap.csv), [1,000 resamples](results/bootstrap_samples.csv) |
| Groups | [Assignments](results/clusters.csv), [quality](results/clustering_results.csv), [shuffled MI](results/clustering_shuffles.csv), [default](results/grouping_default.json) |

The comparison tables contain all four subsets. The agent reads separate
[development rows](data/development/) and [development results](results/development/)
so its tools can reject official test requests before opening those files.
Undefined quantities appear as empty CSV cells or JSON null. Precision, recall
and F1 use zero for a zero denominator. Log-loss uses stable log-softmax.

## Configure the API agent

Check your Google AI Studio project's [billing tier and key](https://aistudio.google.com/apikey),
[model pricing](https://aistudio.google.com/docs/pricing) and
[rate limits](https://aistudio.google.com/rate-limit) before sending questions.
For free-tier use, choose a project with billing disabled and confirm the model
in the [example settings](.env.example) is available to that project.

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
notepad .env
```

Keep `LLM_PROVIDER=gemini`, set `GEMINI_API_KEY` privately and check `GEMINI_MODEL`.
An existing OpenAI installation can use `LLM_PROVIDER=openai`, `OPENAI_API_KEY`
and `OPENAI_MODEL`. Both providers use `LLM_TIMEOUT_SECONDS`. Keep secrets out
of Git, chat and recordings. **Ask agent** sends the question and relevant tool
results to the configured provider. Use the course dataset and sample questions.

The [prompt](prompts/analysis_agent.txt), project settings and [tool schemas](banking77/analysis/tools.py)
start each question. The [controller](banking77/analysis/agent.py) allows 16 model replies, 12 tool
requests and two correction attempts. The [API adapter](banking77/analysis/llm_client.py) links each
result to its call ID. Expand **Tool calls and results** or download the trace.
The app stores interactive traces locally in `results/runtime_traces.jsonl`.

## Reproduce the agent evaluation

1. Check the [12 questions and reference answers](submission/agent_tests.json) offline
   with `python -m scripts.evaluate_agent`. Four questions run three times each. The
   others run once. If statistics change, regenerate and review the references
   with `python -m scripts.evaluate_agent --write-plan`.
2. When ready to contact the API, run `python -m scripts.evaluate_agent --live --delay 20`.
   The [runner](scripts/evaluate_agent.py) prints a directory under `work/agent_evaluation/`.
   Save that path as `$run` in PowerShell. A question can use several requests.
   HTTP 429 pauses the run and records the interruption in `quota_interruptions.jsonl`.
   After the quota resets, use `python -m scripts.evaluate_agent --resume $run --delay 20`
   with the same settings.
3. Review all 20 traces against the pass conditions. In `agent_results.csv`,
   replace each `pending_review` with `pass` or `fail` in `pass_fail`. Preserve
   recorded failures and explain every failure in `review_notes`. Keep all other
   cells unchanged. Compare repeated answers and inspect unsupported claims.
4. Run the [button comparison](scripts/measure_comparison.py) with
   `python -m scripts.measure_comparison`. It opens **Compare models** in
   Streamlit AppTest, selects **Route classifier** and **Selection**, reads
   the largest off-diagonal matrix cell and filters the predictions export.
   It checks the run, labels, counts, source IDs and texts against `model-03`.
   Timings exclude startup, browser rendering and human interaction.
5. Validate all 20 reviewed executions in the completed run directory.

```powershell
$run = Read-Host 'Evaluation directory printed by the runner'
python -m scripts.evaluate_agent --check-results $run
```

Keep local credentials and unrelated app conversations private. Published
traces omit Gemini replay signatures and retain the questions, prompt, model
replies, tool inputs and results, final answers and usage. The CSV references
one-based JSONL line numbers. The runner resumes from its original local
directory, which also holds its lock and provider settings.
