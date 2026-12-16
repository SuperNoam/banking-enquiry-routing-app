# AI development log

Foundations of Data Science, Option A. This log records exchanges from the local
project chat. Quoted prompts and responses are excerpts. Verification comes from
commands and tool output observed in that chat. The live evaluation is pending.

## Design 1 — Preserve the statistical checkpoint

- **Prompt excerpt** “Keep the existing 12 categories, source IDs and split
  assignments.” The user also asked to verify the audited checkpoint locally
  before doing more development.
- **AI response excerpt** “A fresh Windows checkout can convert `config.json` to
  CRLF and fail its frozen SHA256 check.”
- **Decision** The user asked for a fix before committing. Keep the byte hashes
  and make text checkout and writer behaviour consistent across operating systems.
- **Executed verification** All five staged hashes matched the freeze manifest.
  The nine statistics checks passed on Windows. An additional writer check
  confirmed that generated JSON and CSV use LF endings.
- **Code** [`.gitattributes`](../.gitattributes), [`common.py`](../banking77/common.py), checkpoint 1 commit `8d1ff19`.

## Design 2 — Confirm the category-frequency baseline

- **Prompt excerpt** “From what i understand in the confusion count matrix it
  predicated wrong_amount_of_cash_received for every query” and “can u check it
  if that suppose to do that”.
- **AI response excerpt** “The baseline assigns that same probability vector to
  every enquiry, then selects its largest value.”
- **Decision** Keep the page-5 baseline as a reference for the two text models.
  Use the fit-set proportions and the maximum-probability rule when explaining
  its single populated prediction column.
- **Executed verification** Counted 126 of 1,117 fit rows in the largest category,
  checked the saved frequency vector and all baseline predictions against those
  counts, and reproduced the 40/480 official-test accuracy.
- **Code and evidence** [`train_evaluate.py`](../train_evaluate.py), [`results/metrics.csv`](../results/metrics.csv),
  [`results/confusion.csv`](../results/confusion.csv).

## Implementation 1 — Build the five screens

- **Prompt excerpt** “you can continue with checkpoint 2, the five-screen app.”
- **AI response excerpt** “I’ll build the statistical pages around the saved
  outputs and use the existing Router for new enquiries.”
- **Decision** Reuse the frozen classifier and saved outputs for the app. Add
  controls and exports for inspecting evidence on each statistical screen.
- **Executed verification** Checkpoint 2 passed 45 pytest checks. The browser
  exported 240 selection messages and a real route with 12 probabilities. The
  downloaded files were read back and matched to the source data and result.
- **Code** [`app.py`](../app.py), [`app_data.py`](../banking77/app_data.py), [`checks/test_app.py`](../checks/test_app.py),
  checkpoint 2 commit `694f70b`.

## Implementation 2 — Connect the API tools and evaluation runner

- **Prompt excerpt** “continue with checkpoint 3, the API analysis agent. don't
  run live API questions yet.”
- **AI response excerpt** “The brief requires five registered tools and limits
  of 16 model replies, 12 tool requests, and two correction attempts per question.”
- **Decision** Keep project queries in a development-only registry. Use the
  API model for choosing function calls and explaining their returned evidence.
  Assess the integration with scripted replies and an HTTP mock before live runs.
- **Executed verification** A simulated SDK exchange connected each tool result
  to its call ID. The Streamlit Ask test carried a factual result from the
  selection partition to the UI. The offline evaluation check verified 12
  questions and 20 planned runs. The dependent mistake lookup returned two
  matching source rows and the saved run ID.
- **Code** [`tools.py`](../banking77/analysis/tools.py), [`agent.py`](../banking77/analysis/agent.py), [`llm_client.py`](../banking77/analysis/llm_client.py),
  [`evaluate_agent.py`](../scripts/evaluate_agent.py), checkpoint 3 commit `1f8a352`.

## Implementation 3 — Run the agent against Gemini

- **Prompt excerpt** “i want to use gemini api key becuase chatgpt cost money”.
  The user also asked to use a stronger model with their Google AI Plus account.
- **AI response excerpt** “I found a stronger free-tier option in Google’s docs,
  Gemini 4 Hydrogen, and set it as the default.”
- **Decision** Use Gemini 4 Hydrogen within Google AI Studio’s free project
  quota. Keep Gemini’s signed model parts in history and pass each validated
  result back to its function. Pause the live runner on HTTP 429, preserve the
  interruption trace and resume the remaining questions after the limit resets.
- **Executed verification** All 88 local checks passed. A mocked Gemini
  exchange returned the two saved source rows through dependent tool calls.
  A second mock paused during evaluation and resumed to produce all 20 rows.
- **Code** [`llm_client.py`](../banking77/analysis/llm_client.py), [`evaluate_agent.py`](../scripts/evaluate_agent.py),
  [`checks/test_agent.py`](../checks/test_agent.py).

## Checking and debugging 1 — Correct an early commit-readiness assessment

- **Prompt excerpt** “before i commit how do i fix? can u do it for me?”
- **AI response excerpt** “My earlier ready-to-commit assessment needs this
  qualification.” The preceding inspection showed that simulated CRLF conversion
  changed the frozen SHA256 of `config.json`.
- **Correction** Resolved a Windows checkout issue that the initial nine-test
  pass missed. Enforced LF in Git for tracked JSON/CSV and specified LF in the
  shared writers. Preserved the frozen artifact bytes.
- **Executed verification** `git check-attr` showed LF rules for the hashed text
  files. The nine tests and a separate JSON/CSV byte check passed. Staged blobs
  were hashed before the user committed.
- **Code** [`.gitattributes`](../.gitattributes), [`common.py`](../banking77/common.py), checkpoint 1 commit `8d1ff19`.

## Checking and debugging 2 — Correct the shuffle chart

- **Prompt excerpt** “checkpoint 2, the five-screen app” and its local review
  milestone.
- **AI response excerpt** “The browser review caught a histogram rendering issue.
  I fixed it by plotting explicit bin counts”.
- **Correction** In browser testing, the first logarithmic Plotly histogram
  showed the observed-MI line while the shuffled bars were missing. Plotting
  explicit NumPy bin counts produced the intended distribution on the log axis.
- **Executed verification** Reopened the chart and inspected the visible bars,
  labelled observed-MI line and axes. The regression check verifies that the
  plotted counts sum to 100 for each of the six method/count settings. All 45
  checks passed at the end of checkpoint 2.
- **Code** [`app.py`](../app.py), [`checks/test_app.py`](../checks/test_app.py), checkpoint 2 commit `694f70b`.
