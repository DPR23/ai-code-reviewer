"""Train and evaluate the JIT defect-risk model.

Methodology
-----------
* **Temporal split.** For each repo, the oldest 80% of commits train and the
  newest 20% test - the model is always scored on commits from its "future", as
  it would be in production. Random splits leak future information.
* **Label maturity.** The newest 10% of each repo's commits are dropped: bugs in
  them may not have been found and fixed yet, so their "clean" labels are unreliable.
* **Imbalance.** Bug-inducing commits are the minority class, so models use
  balanced class weights and are compared on PR-AUC (average precision), which
  is far more informative than accuracy here.
* **Model selection** uses time-ordered cross-validation on the training set
  only; the test set is touched once, for the final report.
* **Metrics.** ROC-AUC, PR-AUC, and precision among the top 10% riskiest
  changes (with its lift over the base rate) - the number that matters when
  the score is used to decide where reviewers should look hardest.
* **Baselines.** Every model is compared with "predict the prior" and the
  classic "bigger change = riskier" churn heuristic. An ML model that cannot
  beat churn is not worth shipping.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ai_reviewer.risk.features import FEATURE_LABELS, FEATURES

log = logging.getLogger(__name__)
RANDOM_STATE = 42


def candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline([
            ("log1p", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=0.5, max_iter=5000)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, class_weight="balanced", random_state=RANDOM_STATE,
        ),
    }


def load_datasets(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset=["repo", "sha"])
    return df.sort_values(["repo", "timestamp"]).reset_index(drop=True)


def temporal_split(df: pd.DataFrame, test_frac: float = 0.2, immature_frac: float = 0.1
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts, test_parts = [], []
    for _, g in df.groupby("repo", sort=False):
        g = g.sort_values("timestamp")
        g = g.iloc[: int(len(g) * (1 - immature_frac))]
        cut = int(len(g) * (1 - test_frac))
        train_parts.append(g.iloc[:cut])
        test_parts.append(g.iloc[cut:])
    train = pd.concat(train_parts).sort_values("timestamp").reset_index(drop=True)
    test = pd.concat(test_parts).sort_values("timestamp").reset_index(drop=True)
    return train, test


def precision_at_top(y: np.ndarray, scores: np.ndarray, frac: float = 0.1) -> float:
    """Share of truly bug-inducing commits among the `frac` highest-scored ones -
    "if reviewers dig hardest into the top 10% riskiest changes, how often is a bug there?"."""
    if np.ptp(scores) == 0:  # a constant score ranks nothing: expected value is the base rate
        return float(y.mean())
    k = max(1, int(round(len(y) * frac)))
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y[top].mean())


@dataclass
class EvalResult:
    name: str
    scores: np.ndarray
    metrics: dict[str, float]


def evaluate(name: str, y: np.ndarray, scores: np.ndarray, threshold: float | None = 0.5) -> EvalResult:
    p_top = precision_at_top(y, scores, 0.1)
    metrics = {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "precision_at_top10pct": p_top,
        "lift_at_top10pct": float(p_top / y.mean()),
    }
    if threshold is not None:
        pred = (scores >= threshold).astype(int)
        metrics |= {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
        }
    return EvalResult(name, scores, {k: round(v, 4) for k, v in metrics.items()})


def train(data_paths: list[Path], model_out: Path, reports_dir: Path) -> dict:
    df = load_datasets(data_paths)
    train_df, test_df = temporal_split(df)
    X_train, y_train = train_df[FEATURES].to_numpy(float), train_df["label"].to_numpy()
    X_test, y_test = test_df[FEATURES].to_numpy(float), test_df["label"].to_numpy()
    churn_test = test_df["churn"].to_numpy(float)  # the classic "bigger change = riskier" baseline
    log.info("train=%d (%.1f%% buggy)  test=%d (%.1f%% buggy)",
             len(y_train), 100 * y_train.mean(), len(y_test), 100 * y_test.mean())

    # 1. Model selection by time-ordered CV on the training set only.
    cv = TimeSeriesSplit(n_splits=5)
    cv_scores: dict[str, dict[str, float]] = {}
    for name, model in candidate_models().items():
        s = cross_val_score(model, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        cv_scores[name] = {"cv_pr_auc_mean": round(float(s.mean()), 4), "cv_pr_auc_std": round(float(s.std()), 4)}
        log.info("CV %-20s PR-AUC %.3f ± %.3f", name, s.mean(), s.std())
    best_name = max(cv_scores, key=lambda n: cv_scores[n]["cv_pr_auc_mean"])
    log.info("Selected: %s", best_name)

    # 2. Fit every candidate on the full training set; score once on test.
    results: list[EvalResult] = []
    fitted: dict[str, object] = {}
    for name, model in candidate_models().items():
        m = clone(model).fit(X_train, y_train)
        fitted[name] = m
        results.append(evaluate(name, y_test, m.predict_proba(X_test)[:, 1]))
    prior = np.full(len(y_test), y_train.mean())
    results.append(evaluate("baseline_prior", y_test, prior, threshold=None))
    results.append(evaluate("baseline_churn", y_test, churn_test, threshold=None))
    for r in results:
        log.info("TEST %-20s %s", r.name, r.metrics)

    best = fitted[best_name]

    # 3. Global explanation: permutation importance on the test set.
    pi = permutation_importance(best, X_test, y_test, scoring="average_precision",
                                n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    importances = {f: round(float(v), 5) for f, v in zip(FEATURES, pi.importances_mean)}

    # 4. Reference distributions so inference can say "riskier than N% of commits".
    train_scores = np.sort(best.predict_proba(X_train)[:, 1])
    feature_quantiles = {f: np.quantile(train_df[f].to_numpy(float), np.linspace(0, 1, 101)).tolist()
                         for f in FEATURES}

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repos": sorted(df["repo"].unique().tolist()),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "positive_rate_train": round(float(y_train.mean()), 4),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "selected_model": best_name,
        "cross_validation": cv_scores,
        "test": {r.name: r.metrics for r in results},
        "permutation_importance": dict(sorted(importances.items(), key=lambda kv: -kv[1])),
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best, "model_name": best_name, "features": FEATURES,
        "train_scores": train_scores, "feature_quantiles": feature_quantiles,
        "importances": importances, "metrics": report["test"][best_name],
        "trained_at": report["trained_at"], "repos": report["repos"],
    }, model_out, compress=3)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    _plot_curves(results, y_test, reports_dir / "roc_pr_curves.png")
    _plot_importance(importances, best_name, reports_dir / "feature_importance.png")
    log.info("Saved model -> %s, reports -> %s", model_out, reports_dir)
    return report


# ---------------------------------------------------------------- plotting
# Reference palette (light mode): categorical slots in fixed order, gray for baselines.
SERIES = ["#257de0", "#f47230", "#00b894"]
BASELINE = "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PRETTY = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
          "gradient_boosting": "Gradient boosting", "baseline_churn": "Churn heuristic",
          "baseline_prior": "Prior (no skill)"}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def _plot_curves(results: list[EvalResult], y: np.ndarray, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    models = [r for r in results if not r.name.startswith("baseline")]
    for r, color in zip(models, SERIES):
        fpr, tpr, _ = roc_curve(y, r.scores)
        prec, rec, _ = precision_recall_curve(y, r.scores)
        label = f"{PRETTY[r.name]} ({r.metrics['roc_auc']:.2f})"
        ax1.plot(fpr, tpr, color=color, lw=1.8, solid_capstyle="round", label=label)
        ax2.plot(rec, prec, color=color, lw=1.8, solid_capstyle="round",
                 label=f"{PRETTY[r.name]} ({r.metrics['pr_auc']:.2f})")
    churn = next(r for r in results if r.name == "baseline_churn")
    fpr, tpr, _ = roc_curve(y, churn.scores)
    prec, rec, _ = precision_recall_curve(y, churn.scores)
    ax1.plot(fpr, tpr, color=BASELINE, lw=1.4, ls="--", label=f"Churn heuristic ({churn.metrics['roc_auc']:.2f})")
    ax2.plot(rec, prec, color=BASELINE, lw=1.4, ls="--", label=f"Churn heuristic ({churn.metrics['pr_auc']:.2f})")
    ax1.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls=":")
    ax2.axhline(y.mean(), color=GRID, lw=1.2, ls=":")
    ax2.annotate(f"No skill ({y.mean():.2f})", (0.02, y.mean()), xytext=(0, -11),
                 textcoords="offset points", ha="left", color=TEXT_2, fontsize=8)

    _style(ax1, "ROC curve (test set, AUC)", "False positive rate", "True positive rate")
    _style(ax2, "Precision-recall (test set, AP)", "Recall", "Precision")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        leg = ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is ax1 else "upper right")
        for t in leg.get_texts():
            t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def _plot_importance(importances: dict[str, float], model_name: str, out: Path, top: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(importances.items(), key=lambda kv: -kv[1])[:top][::-1]
    labels = [FEATURE_LABELS[k] for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(items) + 1.2), dpi=150)
    ax.barh(labels, values, color=SERIES[0], height=0.6)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.3f}", (v, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_2)
    _style(ax, f"What drives the risk score - {PRETTY[model_name]}",
           "Drop in test PR-AUC when the feature is shuffled", "")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", colors=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
