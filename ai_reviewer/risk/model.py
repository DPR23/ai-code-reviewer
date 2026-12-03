"""Load the trained risk model and score a change (whole PR and per file)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from ai_reviewer.diff_parser import FileDiff
from ai_reviewer.risk.features import FEATURE_LABELS, extract_features, relevant_files

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "risk_model.joblib"

# Features that only make sense as "more is riskier" explanations.
EXPLAINABLE = {
    "la", "churn", "nf", "nd", "ns", "entropy", "n_hunks", "max_hunk_churn",
    "n_source_files", "n_new_files", "branch_tokens_added", "max_indent_added",
    "dangerous_calls", "broad_except", "todo_markers", "suppressions",
    "debug_prints", "hardcoded_secrets", "is_fix",
}


@dataclass
class RiskFactor:
    feature: str
    label: str
    value: float
    percentile: float  # share of training commits with a lower value

    def describe(self) -> str:
        if self.feature == "is_fix":
            return "Bug-fix change (fixes are statistically more likely to introduce new bugs)"
        value = f"{self.value:.0f}" if float(self.value).is_integer() else f"{self.value:.2f}"
        return f"{self.label}: {value} (higher than {self.percentile:.0f}% of historical commits)"


@dataclass
class FileRisk:
    path: str
    probability: float
    percentile: float


@dataclass
class RiskReport:
    probability: float  # model output (class-weighted, so read it as a ranking score)
    percentile: float  # riskier than this % of training commits
    level: str  # Low | Medium | High
    factors: list[RiskFactor] = field(default_factory=list)
    files: list[FileRisk] = field(default_factory=list)
    model_name: str = ""

    def to_prompt(self) -> str:
        lines = [
            f"Overall risk: {self.level} - riskier than {self.percentile:.0f}% of historical commits "
            f"(model: {self.model_name}).",
        ]
        if self.factors:
            lines.append("Main risk factors:")
            lines += [f"- {f.describe()}" for f in self.factors]
        if self.files:
            lines.append("Per-file risk (highest first):")
            lines += [f"- {f.path}: riskier than {f.percentile:.0f}% of commits" for f in self.files[:15]]
        return "\n".join(lines)


def level_for(percentile: float) -> str:
    if percentile >= 85:
        return "High"
    if percentile >= 50:
        return "Medium"
    return "Low"


class RiskModel:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.model_name: str = bundle["model_name"]
        self.features: list[str] = bundle["features"]
        self.train_scores: np.ndarray = np.asarray(bundle["train_scores"])
        self.quantiles: dict[str, list[float]] = bundle["feature_quantiles"]
        self.importances: dict[str, float] = bundle["importances"]
        self.metrics: dict[str, float] = bundle.get("metrics", {})

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "RiskModel":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Train one with: python -m ai_reviewer train --data data/*.csv"
            )
        return cls(joblib.load(path))

    def _predict(self, feats: dict[str, float]) -> float:
        x = np.array([[feats[f] for f in self.features]], dtype=float)
        return float(self.model.predict_proba(x)[0, 1])

    def _score_percentile(self, p: float) -> float:
        return 100.0 * np.searchsorted(self.train_scores, p, side="left") / len(self.train_scores)

    def _feature_percentile(self, name: str, value: float) -> float:
        grid = np.asarray(self.quantiles[name])
        return min(100.0, float(np.searchsorted(grid, value, side="left")))  # 101-point grid -> 0..100

    def _factors(self, feats: dict[str, float], top: int = 4) -> list[RiskFactor]:
        candidates = []
        for name in self.features:
            if name not in EXPLAINABLE or self.importances.get(name, 0) <= 0 or feats[name] <= 0:
                continue
            pct = self._feature_percentile(name, feats[name])
            if name == "is_fix" or pct >= 80:
                weight = self.importances[name] * (pct / 100.0 if name != "is_fix" else 0.8)
                candidates.append((weight, RiskFactor(name, FEATURE_LABELS[name], feats[name], pct)))
        candidates.sort(key=lambda t: -t[0])
        return [f for _, f in candidates[:top]]

    def score(self, files: list[FileDiff], message: str = "") -> RiskReport:
        feats = extract_features(files, message)
        p = self._predict(feats)
        pct = self._score_percentile(p)

        per_file = []
        for f in relevant_files(files):
            fp = self._predict(extract_features([f], message))
            per_file.append(FileRisk(f.path, fp, self._score_percentile(fp)))
        per_file.sort(key=lambda fr: -fr.probability)

        return RiskReport(
            probability=p, percentile=pct, level=level_for(pct),
            factors=self._factors(feats), files=per_file, model_name=self.model_name,
        )
