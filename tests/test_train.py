"""End-to-end: train on a synthetic dataset, then score a diff with the saved model."""

import json

import numpy as np
import pandas as pd

from ai_reviewer.diff_parser import parse_unified_diff
from ai_reviewer.risk.features import FEATURES
from ai_reviewer.risk.model import RiskModel
from ai_reviewer.risk.train import precision_at_top, temporal_split, train


def synthetic_dataset(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.poisson(2, n).astype(float) for f in FEATURES})
    df["la"] = rng.lognormal(3, 1.2, n).round()
    df["entropy"] = rng.uniform(0, 1, n)
    # Bigger changes are buggier - a learnable signal.
    p = 1 / (1 + np.exp(-(np.log1p(df["la"]) - 3.5)))
    df["label"] = (rng.uniform(size=n) < p).astype(int)
    df["repo"] = np.where(np.arange(n) % 2 == 0, "a", "b")
    df["sha"] = [f"{i:040x}" for i in range(n)]
    df["timestamp"] = np.arange(n)
    df["subject"] = "change"
    return df


def test_temporal_split_keeps_test_in_the_future():
    df = synthetic_dataset()
    tr, te = temporal_split(df)
    for repo in ("a", "b"):
        assert tr[tr.repo == repo].timestamp.max() < te[te.repo == repo].timestamp.min()
    # newest 10% per repo dropped as label-immature
    assert len(tr) + len(te) == 2 * int(300 * 0.9)


def test_precision_at_top():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    assert precision_at_top(y, np.arange(10)[::-1].astype(float), 0.1) == 1.0
    assert precision_at_top(y, np.ones(10), 0.1) == 0.2  # constant score -> base rate


def test_train_and_score(tmp_path, sample_diff):
    csv = tmp_path / "synthetic.csv"
    synthetic_dataset().to_csv(csv, index=False)
    report = train([csv], tmp_path / "model.joblib", tmp_path / "reports")

    assert report["selected_model"] in {"logistic_regression", "random_forest", "gradient_boosting"}
    assert report["test"][report["selected_model"]]["roc_auc"] > 0.6
    assert (tmp_path / "reports" / "roc_pr_curves.png").stat().st_size > 0
    assert json.loads((tmp_path / "reports" / "metrics.json").read_text())["n_train"] > 0

    model = RiskModel.load(tmp_path / "model.joblib")
    risk = model.score(parse_unified_diff(sample_diff), "Add runner")
    assert 0 <= risk.percentile <= 100 and risk.level in {"Low", "Medium", "High"}
    assert {f.path for f in risk.files} == {"app/server.py", "app/new_mod.py", "new_name.py", "gone.py"}
    assert "Overall risk" in risk.to_prompt()
