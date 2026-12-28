# BANKING77 customer-enquiry routing app

Foundations of Data Science, Option A. The app routes enquiries across 12 banking
categories and lets a support manager inspect the evidence behind each result.

[Watch the narrated demo (3 minutes, MP4)](submission/Banking77-demo.mp4)

[Project report](submission/report.pdf) · [AI development log](submission/ai_log.md) ·
[Agent evaluation plan](submission/agent_tests.json)

The [reviewed results](submission/agent_results.csv) cover all 20 planned live
executions. Seventeen passed. One answer (`data-02`, trace 4) attributed both
duplicate pairs to fit, and two requests failed with HTTP 503. See the
[traces](submission/agent_traces.jsonl) and the separate
[quota interruption](submission/quota_interruptions.jsonl). The report compares the
agent with three [automated Streamlit trials](submission/ui_comparison.json) and
one timed manual run.

The 20 executions ran on 22 and 23 December 2026 with the agent code at `21170bc`
and no automatic retry. Executions 11 to 20 resumed after the daily quota reset.
The HTTP 503 retry and the unrecognised-category check were added afterwards.
An earlier start on 21 December, which stopped after one HTTP 503 failure, is not
counted.

All 20 original traces are unchanged. The AI log records the initial review.
The plan here (version 2) keeps the original questions and repetitions, separates
the duplicate counts and links group references to their saved assignments.
The original plan and grading are available in commit `445f1a5`.

## Run the app

Install [Python 3.12](.python-version) and open PowerShell in the repository
root. For a new environment, run both lines below. If you already have an
environment, set `$python` to its executable and skip creation. For example,
the original Windows environment uses `$python = '.\.venv\python.exe'`.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
```

Install the [pinned packages](requirements.txt) and download the fixed MiniLM
feature encoder once (about 90 MB). Run the offline checks, then start the app.
Use the same `$python` setting in each new PowerShell window.

```powershell
& $python -m pip install -r requirements.txt
& $python -m scripts.download_models
& $python -m pytest checks
& $python -m streamlit run app.py
```

| Screen | What to inspect |
| --- | --- |
| Data overview | Filter development messages by subset and category. Check counts, lengths, source IDs and original text. |
| Route an enquiry | Enter a message. Inspect the top three labels, all 12 probabilities, confidence and review decision. Download the result. |
| Explore request groups | Browse K-means and Gaussian mixtures at 6, 12 or 18 groups. Check representatives, stability and agreement with the labels. |
| Compare models | Select a model and subset. Inspect errors, confusion counts, calibration, the review rule and the paired bootstrap. Export CSVs. |
| Ask the analysis agent | With a configured API key, ask a development-data question and inspect the answer, references and tool calls. |

At startup the [app](app.py) loads the saved classifier and MiniLM encoder
and prepares the agent's project settings. Route and the prediction tool reuse
the same classifier. Only **Ask** needs an API key. The [checks](checks/)
cover all five screens, exports, fitted statistics,
tool validation, mocked provider requests and the evaluation runner.

**Route an enquiry** and the agent's `predict_enquiry` tool count tokens with
the saved encoder's tokenizer. The 256-token limit includes both boundary
markers. If a message exceeds it, shorten the enquiry before resubmitting.
Neither entry point returns a prediction for a truncated message.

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
filtering. Each retained row carries the original text, label, spreadsheet row
and file hash. `source_csv_line` counts the header as row 1. Embedded line
breaks can shift line numbers in a text editor. Duplicate groups stay together.
The seed-42 split preserves 1,117 fit,
240 selection and 240 calibration messages. The 480 retained official test
messages are evaluated after the settings and fitted models are frozen.

Open **Data overview → Split and duplicate audit** to compare the selected
subset (`subset_audit`) with all 1,597 development rows (`training_audit`).
Fit contains one duplicate pair, selection has none and calibration contains
one. Both pairs have consistent labels.

Run the following **only to regenerate** the saved models, settings and results.

```powershell
& $python train_evaluate.py --config config/config.json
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

### Reading the calibration and review results

In [calibration.csv](results/calibration.csv), `split`, `model_id`,
`probability_version` and `run_id` identify the evaluation. Filter by `kind`
to read the three types of rows.

| `kind` | Rows per subset | What each row measures |
| --- | ---: | --- |
| `confidence_bin` | 20 | Ten bins each for original and adjusted probabilities. `count`, `mean_confidence` and `fraction_correct` describe the messages in a bin. Only the last bin includes its upper bound. |
| `threshold_trial` | 5 | One trial per cutoff from 0.5 to 0.9 in steps of 0.1. `chosen` marks the cutoff selected on calibration and applied unchanged to every subset. |
| `saved_rule` | 1 | The frozen rule's outcome, including `accepted`, `review_required` and `wrong_accepted`. |

For both review row types, `coverage` is accepted divided by total messages
and `error` is wrong accepted divided by accepted. Error is blank when none
are accepted. Empty bins have zero count and blank averages. Fields that do
not apply to a row are also blank.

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

## Reproduce the agent evaluation and report

### Check the submitted evidence offline

Group numbers can change after retraining. To reproduce `group-03` (trace 15),
open **Explore request groups → Submitted evaluation** and choose **Gaussian
mixture**, **6** groups, **Group 0**. The saved version of `gmm_k6_seed0` is
`gmm_k6_seed0@501441170d6b73e1`. It contains 275 enquiries, including 104
labelled Card delivery. Choose **Current results** to inspect a new fit.

The [group snapshot](banking77/group_snapshot.py) for the original traces
uses the [fit rows](submission/groups/fit.csv),
[assignments](submission/groups/clusters.csv),
[quality measures](submission/groups/clustering_results.csv) and
[label shuffles](submission/groups/clustering_shuffles.csv) from commit
`445f1a5`. The plan stores the full SHA-256 fingerprint of these files.
The app and CSV downloads show its first 16 characters in the group run ID.
New evaluations archive their files before the first question, record the
version in group results and traces, and verify the archive when resuming.

These commands check the saved plan and match the reviewed results to their
traces. They rebuild the report in `work/` using the original 22-second manual
comparison and original submission commit. No API key is needed.

```powershell
& $python -m scripts.evaluate_agent
& $python -m scripts.evaluate_agent --check-results submission
& $python -m scripts.build_report --evaluation submission --manual-seconds 22 --code-baseline 445f1a5 --output work/report.pdf
```

### Run a new evaluation with an API key

1. Check the [12 questions and reference answers](submission/agent_tests.json) offline
   with `& $python -m scripts.evaluate_agent`. Four questions run three times each. The
   others run once. For a new run, use `& $python -m scripts.evaluate_agent --write-plan`
   and review `work/agent_tests.json`. This local plan uses the current groups
   and takes precedence for new live runs. It leaves the submitted plan intact.
2. When ready to contact the API, run `& $python -m scripts.evaluate_agent --live --delay 20`.
   The [runner](scripts/evaluate_agent.py) prints a directory under `work/agent_evaluation/`.
   Save that path as `$run` in PowerShell. A question can use several requests.
   HTTP 429 pauses the run and records the interruption in `quota_interruptions.jsonl`.
   After the quota resets, use `& $python -m scripts.evaluate_agent --resume $run --delay 20`
   with the same settings.
3. Review all 20 traces against the pass conditions. In `agent_results.csv`,
   replace each `pending_review` with `pass` or `fail` in `pass_fail`. Preserve
   recorded failures and explain every failure in `review_notes`. Keep all other
   cells unchanged. Compare repeated answers and inspect unsupported claims.
4. Run the [button comparison](scripts/measure_comparison.py) with
   `& $python -m scripts.measure_comparison`. It opens **Compare models** in
   Streamlit AppTest, selects **Route classifier** and **Selection**, reads
   the largest off-diagonal matrix cell and filters the predictions export.
   It checks the run, labels, counts, source IDs and texts against `model-03`.
   Timings exclude startup, browser rendering and human interaction.
5. Time one manual run by hand, from opening **Compare models** through selecting
   **Route classifier** and **Selection**, finding the largest off-diagonal
   confusion count and filtering the predictions CSV for the matching texts.
   Verify the pair, count and examples against the `model-03` reference.
6. Validate all 20 reviewed executions, then rebuild the report with the
   [offline report builder](scripts/build_report.py). Use the actual directory
   and the measured time in seconds.

```powershell
$run = Read-Host 'Evaluation directory printed by the runner'
& $python -m scripts.evaluate_agent --check-results $run
$seconds = Read-Host 'Seconds for the verified manual comparison'
& $python -m scripts.build_report --evaluation $run --manual-seconds $seconds --output work/new-evaluation.pdf
```

The builder requires the submitted configuration and reference plan, including
the group version. It includes written analysis of the submitted runs. Review the
timings, failures, tool calls and conclusions against any new evidence
before publishing a replacement.

Keep local credentials and unrelated app conversations private. Published
traces omit Gemini replay signatures and retain the questions, prompt, model
replies, tool inputs and results, final answers and usage. The CSV references
one-based JSONL line numbers. The runner resumes from its original local
directory, which also holds its lock and provider settings.

Before submission, inspect the published evidence for sensitive data and check
every page of the final PDF.
