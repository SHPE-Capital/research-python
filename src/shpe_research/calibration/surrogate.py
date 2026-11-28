"""Bootstrap ensembles of gradient-boosted regressors used to rank candidate configs.

Each ensemble yields a predicted score (mean) and a disagreement measure (std) per
candidate. Everything is seeded, so identical inputs and seed give identical output.
Predictions only prioritise configurations for an actual account replay; they are
never accepted as observed performance.

Surrogate is driven by the protocol's surrogate section (MO-D3/D4 search).
SurrogateEnsemble is the keyword-configured variant used by the RM9 pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from shpe_research.config.momentum import SurrogateSection
from shpe_research.strategies.momentum.breakout.grid import Config, GridDomain, feature_vector


@dataclass(frozen=True)
class SurrogatePrediction:
    """Ensemble output: ``mean`` and population ``std`` (ddof=0), each shape ``(m,)``."""

    mean: np.ndarray
    std: np.ndarray


class Surrogate:
    """Bootstrap ensemble of ``HistGradientBoostingRegressor`` models."""

    def __init__(self, cfg: SurrogateSection, seed: int) -> None:
        """Bind the ensemble settings and seed; nothing is fitted until ``fit``.

        Inputs: ``surrogate`` section (model count and hyperparameters) and the seed from which the
        bootstrap resamples and each model's random state are drawn. Timing: holds no data.
        """
        self._cfg = cfg
        self._seed = seed
        self._models: list[HistGradientBoostingRegressor] = []

    @property
    def fitted(self) -> bool:
        """True once ``fit`` has been called."""
        return bool(self._models)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Surrogate:
        """Fit ``n_models`` models on bootstrap resamples, replacing any previous fit.

        Inputs: ``X`` (n, d) features and ``y`` (n,) scores of already-evaluated
        configs, n >= 2. Output: self. Timing: uses only the rows passed, so the
        caller decides which evaluations are known at the fit date.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        if n < 2 or len(X) != n:
            raise ValueError("fit needs X and y with the same length >= 2")
        c = self._cfg
        models = []
        for i in range(c.n_models):
            idx = np.random.default_rng([self._seed, i]).integers(0, n, n)
            model = HistGradientBoostingRegressor(
                max_iter=c.max_iter,
                learning_rate=c.learning_rate,
                max_leaf_nodes=c.max_leaf_nodes,
                min_samples_leaf=c.min_samples_leaf,
                l2_regularization=c.l2_regularization,
                early_stopping=False,
                random_state=int(np.random.SeedSequence([self._seed, i]).generate_state(1)[0]),
            )
            models.append(model.fit(X[idx], y[idx]))
        self._models = models
        return self

    def predict(self, X: np.ndarray) -> SurrogatePrediction:
        """Predict mean score and model disagreement for candidate rows ``X`` (m, d).

        Output: ``SurrogatePrediction``; raises ``RuntimeError`` if not fitted.
        Timing: pure function of the fitted models; no data is read.
        """
        if not self._models:
            raise RuntimeError("Surrogate.predict called before fit")
        X = np.asarray(X, dtype=np.float64)
        preds = np.stack([m.predict(X) for m in self._models])
        return SurrogatePrediction(mean=preds.mean(axis=0), std=preds.std(axis=0, ddof=0))


def encode(configs: Sequence[Config], domain: GridDomain) -> np.ndarray:
    """Stack ``feature_vector`` of each config into a float64 (n, d) matrix.

    Inputs: configs and their grid domain. Output: feature matrix. Timing: depends
    only on the configs, not on any data.
    """
    return np.array([feature_vector(c, domain) for c in configs], dtype=np.float64)


def rank_usefulness(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rank correlation between predicted and next-batch actual scores.

    Inputs: equal-length arrays. Output: rho in [-1, 1], or nan if n < 3 or either
    side is constant. Timing: ``actual`` must be scores realised after the
    prediction was made; this function only compares them.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if len(predicted) < 3 or np.ptp(predicted) == 0 or np.ptp(actual) == 0:
        return float("nan")
    return float(spearmanr(predicted, actual).statistic)


class SurrogateEnsemble:
    """Bootstrap ensemble of histogram gradient-boosting regressors.

    Inputs are configuration feature vectors and *actual* historical objective
    scores known at the calibration cutoff.  ``predict`` returns only proposal
    metadata; downstream selection must evaluate nominated configurations.
    """

    def __init__(
        self,
        n_estimators: int = 5,
        *,
        seed: int = 0,
        max_iter: int = 100,
        learning_rate: float = 0.08,
        max_leaf_nodes: int = 15,
        min_samples_leaf: int = 5,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.model_params = {
            "max_iter": int(max_iter),
            "learning_rate": float(learning_rate),
            "max_leaf_nodes": int(max_leaf_nodes),
            "min_samples_leaf": int(min_samples_leaf),
        }
        self.models: list[HistGradientBoostingRegressor] = []

    def fit(self, features: np.ndarray, scores: np.ndarray) -> SurrogateEnsemble:
        """Fit on actual replay scores available at the current cutoff."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(scores, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("features must be 2-D and scores must be a matching 1-D array")
        if len(y) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("surrogate training needs at least two finite observations")
        rng = np.random.default_rng(self.seed)
        self.models = []
        for i in range(self.n_estimators):
            sample = rng.integers(0, len(y), size=len(y))
            model = HistGradientBoostingRegressor(random_state=self.seed + i, **self.model_params)
            model.fit(x[sample], y[sample])
            self.models.append(model)
        return self

    def predict(self, features: np.ndarray) -> SurrogatePrediction:
        """Return ensemble mean and disagreement for unevaluated feature rows."""
        if not self.models:
            raise RuntimeError("fit must be called before predict")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("features must be a finite 2-D array")
        predictions = np.vstack([model.predict(x) for model in self.models])
        return SurrogatePrediction(predictions.mean(axis=0), predictions.std(axis=0))
