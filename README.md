# PatchLens: AI code review for GitHub pull requests

**[Try the live demo](https://patchlens-ta7d.onrender.com)**: paste a public pull request link and see its risk report (free hosting, so the first visit can take a minute).

An AI reviewer for GitHub pull requests that combines **classical machine learning** with a **large language model**:

1. **ML defect-risk model.** A scikit-learn model, trained on 8,583 labelled commits from five open-source Python projects, predicts how likely a change is to introduce a bug. This is *just-in-time defect prediction*. The labels come from the SZZ algorithm, which traces bug fixes back to the commits that caused them.
2. **LLM reviewer.** Claude reads the diff together with the risk report and returns structured review comments: severity, category, explanation and an optional one-click fix. They're posted as **inline comments on the PR**.

It runs as a **GitHub Action** on every PR, or as a **CLI** against a PR URL, a diff file or a local git range.

```mermaid
flowchart LR
    PR[Pull request] --> D[Diff parser]
    D --> F[Feature extraction<br/>size · diffusion · code signals]
    F --> M[Risk model<br/>scikit-learn]
    M --> R[Risk report<br/>score · factors · riskiest files]
    D --> P[Prompt builder<br/>line-numbered diff]
    R --> P
    P --> C[Claude<br/>structured output]
    C --> V[Validator<br/>anchor comments to diff lines]
    V --> G[GitHub review<br/>summary + inline comments]

    subgraph Offline training
      H[Git history] --> S[SZZ labelling] --> T[Train · temporal CV · evaluate] --> M
    end
```

## Results

The model is trained on [requests](https://github.com/psf/requests), [flask](https://github.com/pallets/flask), [click](https://github.com/pallets/click), [black](https://github.com/psf/black) and [httpx](https://github.com/encode/httpx): 8,583 labelled commits. After setting aside the newest 10% of each repo (see *label maturity* below), 6,177 are used for training and 1,547 for testing. The test set is the **newest** 20% of each repo, so every score below comes from commits in the model's future.

| Model (test set) | ROC-AUC | PR-AUC | Precision in top 10% riskiest | Lift |
|---|---|---|---|---|
| **Logistic regression** (selected by CV) | **0.751** | **0.390** | **47.7%** | **2.8×** |
| Random forest | 0.745 | 0.371 | 45.2% | 2.6× |
| Gradient boosting | 0.733 | 0.352 | 41.9% | 2.4× |
| Baseline: bigger change = riskier | 0.705 | 0.324 | 40.0% | 2.3× |
| Baseline: no skill (base rate) | 0.500 | 0.172 | 17.2% | 1.0× |

**How to read it:** 17% of test commits were later found to introduce a bug. Among the 10% of commits the model flags as riskiest, **48%** did. That's 2.8× better than picking at random, and it beats the classic "big changes are risky" heuristic. A ROC-AUC around 0.75 is in line with published JIT defect prediction results.

![ROC and precision-recall curves](reports/roc_pr_curves.png)
![Permutation feature importance](reports/feature_importance.png)

Full metrics, including cross-validation scores and all permutation importances, are in [`reports/metrics.json`](reports/metrics.json).

## Quick start

```bash
git clone <this repo> && cd ai-code-reviewer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

**Credentials for Claude.** Sign in with `ant auth login` (the Anthropic CLI; this uses a Claude Console account, which is separate from claude.ai). Or create an API key in the [Claude Console](https://platform.claude.com/) and `export ANTHROPIC_API_KEY=...`. For PRs in private repos, also `export GITHUB_TOKEN=...`.

```bash
# Full review of a PR (prints the review; nothing is posted)
python -m ai_reviewer review --pr https://github.com/owner/repo/pull/123

# ...and publish it on the PR as a review with inline comments
python -m ai_reviewer review --pr owner/repo#123 --post

# Review local work before opening a PR
python -m ai_reviewer review --git-range main...HEAD

# ML risk score only (no LLM call, free)
python -m ai_reviewer score --diff changes.diff --title "Fix cache invalidation"
```

To run the demo page yourself: `pip install -e ".[web]"`, then `uvicorn ai_reviewer.web:app` and open http://localhost:8000.

Useful flags: `--no-llm` (risk report only), `--effort low|medium|high|xhigh|max`, `--max-comments N`, `--llm-model <model id>`, `--json-out review.json`.

## Use it as a GitHub Action

1. Push this project to your GitHub account.
2. In the repository you want reviewed, add an `ANTHROPIC_API_KEY` secret (Settings → Secrets and variables → Actions).
3. Add `.github/workflows/ai-review.yml`:

```yaml
name: AI Code Review
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
permissions:
  contents: read
  pull-requests: write
jobs:
  review:
    if: github.event.pull_request.draft == false
    runs-on: ubuntu-latest
    steps:
      - uses: <your-github-user>/ai-code-reviewer@main
        with:
          anthropic-api-key: ${{ secrets.ANTHROPIC_API_KEY }}
          # model: claude-opus-5-5    effort: high    max-comments: 20    risk-only: "false"
```

This repository already includes that workflow for itself, in [`.github/workflows/ai-review.yml`](.github/workflows/ai-review.yml). PRs from forks don't receive secrets, so for them the action posts only the free ML risk report.

## How it works

### 1. Labelling history with SZZ (`ai_reviewer/risk/mining.py`)

For each repository:

1. Find **bug-fixing commits**: those whose subject mentions fix, bug, crash, regression and similar words.
2. For every line a fix deletes or changes, run `git blame` on the fix's parent to find the commit that **last touched that line**.
3. Label those commits **bug-inducing (1)**. Every other commit is **clean (0)**.

On top of plain SZZ: whitespace-only changes are ignored (`blame -w`), blank and comment lines are skipped, and "fixes" touching more than 20 files are excluded because mass refactors blame everything. Commits that only change docs or config, and bulk reformatting commits over 5,000 changed lines, are dropped.

### 2. Features (`ai_reviewer/risk/features.py`)

One function turns either a historical commit or a PR diff into 27 features, so training and inference see identical inputs:

| Group | Features |
|---|---|
| Size | lines added / deleted, churn, hunks, largest hunk, share of deletions |
| Diffusion | files, directories, top-level modules, entropy of change across files |
| Content | branching tokens added/removed, deepest nesting, average line length |
| Risky patterns | `eval`/`exec`/`subprocess`/`pickle`, bare `except`, TODO/FIXME, lint suppressions, debug prints, possible hard-coded secrets |
| Context | touches tests, new/deleted files, is a bug fix, title length |

### 3. Training methodology (`ai_reviewer/risk/train.py`)

- **Temporal split.** Train on each repo's oldest 80%, test on the newest 20%. A random split would leak the future into training.
- **Label maturity.** The newest 10% of commits are dropped, because their bugs may not have been found yet.
- **Class imbalance.** Balanced class weights; models are compared on **PR-AUC**, not accuracy.
- **Model selection.** Five-fold `TimeSeriesSplit` cross-validation on the training set only. The test set is used once, at the end.
- **Baselines.** Every model must beat the base rate and the churn heuristic.
- **Explainability.** Permutation importance gives the global picture. For each PR, features are compared with their training distribution to list the main factors, e.g. *"Lines added: 368 (higher than 99% of historical commits)"*. Each file is also scored on its own to rank the riskiest files.

### 4. LLM review (`ai_reviewer/llm_reviewer.py`)

- **Line-numbered diff.** Every line is prefixed with its new-file line number, so Claude can anchor comments precisely.
- **Risk-guided attention.** The ML report goes into the prompt. Claude is told to use it to decide where to look hardest, not as evidence of a bug.
- **Structured outputs.** The response is validated against a Pydantic schema (`ReviewResult`: summary, verdict, comments with path, line range, severity, category, body and suggestion), so there's no fragile text parsing.
- **Validation before posting.** GitHub rejects reviews that point at lines outside the diff. Each comment is checked against the parsed diff, and anything that can't be anchored becomes a general comment instead of being lost.
- **Large PRs.** Files are packed into batches, riskiest first. A single file too large for one request is listed as "not reviewed" rather than silently truncated. Lock files, generated files and binaries are skipped and listed.
- **Safety.** The PR text is treated as untrusted, and the prompt tells Claude not to follow instructions found in it. The bot always posts a `COMMENT` review: it never approves or blocks a PR.
- **Model settings.** `claude-opus-5-5` with adaptive thinking and `effort: high`, streamed. Server-side refusal fallbacks are enabled (`fallbacks: "default"`), so a security-heavy diff that trips a safety classifier is retried on Anthropic's recommended fallback model instead of failing.

## Train your own model

```bash
# Mine any repos (URLs are cloned into data/repos/, local paths work too)
python -m ai_reviewer build-dataset https://github.com/psf/requests https://github.com/pallets/flask \
    https://github.com/pallets/click https://github.com/psf/black https://github.com/encode/httpx \
    --max-commits 6000

# Train, evaluate, and write models/risk_model.joblib + reports/
python -m ai_reviewer train --data data/*.csv
```

Mining all five repos takes a couple of minutes and training about 15 seconds on a laptop. The mined CSVs are committed in `data/`, so you can retrain without re-mining. For best results on your own codebase, add your repo's history to the training data.

## Project structure

```
ai_reviewer/
  cli.py             # build-dataset | train | score | review
  diff_parser.py     # unified diff -> files, hunks, line numbers
  llm_reviewer.py    # prompt, Claude call, schema, comment validation, batching
  github_client.py   # fetch PR + diff, post review with inline comments
  formatter.py       # markdown review body
  web.py, web.html   # the live demo: risk report only, no Claude call
  risk/
    mining.py        # git mining + SZZ labelling
    features.py      # JIT feature extraction
    train.py         # model selection, evaluation, plots
    model.py         # inference + explanations
models/risk_model.joblib   # trained model (logistic regression)
data/*.csv                 # labelled datasets
reports/                   # metrics.json and charts
tests/                     # 46 tests (parser, features, SZZ on a synthetic repo, training, LLM logic with a fake client, demo)
action.yml                 # reusable GitHub Action
```

Run the tests with `pytest`. They need no network access or API key.

## Limitations and ideas for extension

- **SZZ labels are noisy.** Some "fixes" aren't bug fixes, and some blamed lines weren't the real cause. Expect the true model quality to be somewhat different from the measured numbers.
- **Trained on Python libraries.** The features are language-agnostic, but the weights reflect these five projects. Retrain on your own history for your codebase.
- **The reviewer sees only the diff,** not whole files. Fetching full file contents for small PRs would give Claude more context.
- **Extensions:** developer-experience features (author's prior commits), SHAP values for per-PR explanations, calibrated probabilities, a feedback loop that learns from which AI comments get resolved, and caching to skip unchanged files on `synchronize` events.
