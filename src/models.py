"""Model wrappers and unified evaluation for KDD Cup 1999 anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)


# ---------------------------------------------------------------------------
# Unified wrapper — unsupervised outlier detectors
# ---------------------------------------------------------------------------

class OutlierWrapper:
    """Thin wrapper to give sklearn outlier detectors a unified API."""

    def __init__(self, estimator, name: str):
        """
        Parameters
        ----------
        estimator : sklearn estimator with fit() and score_samples() / decision_function().
        name      : human-readable model name.
        """
        self.estimator = estimator
        self.name      = name

    def fit(self, X_normal) -> "OutlierWrapper":
        """Fit on normal-traffic samples only."""
        self.estimator.fit(X_normal)
        return self

    def score_samples(self, X) -> np.ndarray:
        """Anomaly score — higher means more anomalous (attack)."""
        if hasattr(self.estimator, "score_samples"):
            return -self.estimator.score_samples(X)
        return -self.estimator.decision_function(X)

    def predict_binary(self, X) -> np.ndarray:
        """Return 1 (attack) / 0 (normal) using sklearn's internal threshold.

        NOTE: when the model is fit on normal-only data the internal
        threshold may be unreliable.  Prefer `threshold_predict()` instead.
        """
        raw = self.estimator.predict(X)   # sklearn: 1=inlier, -1=outlier
        return (raw == -1).astype(int)

    def threshold_predict(self, X, threshold: float) -> np.ndarray:
        """Return binary predictions using an explicit anomaly-score threshold.

        Parameters
        ----------
        X         : Feature matrix (test set).
        threshold : Scores >= threshold → attack (1), else normal (0).
                    Derive this from a held-out normal validation set:
                    ``thr = scores_val.mean() + 2 * scores_val.std()``

        Returns
        -------
        np.ndarray of 0/1 predictions.
        """
        return (self.score_samples(X) >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def build_isolation_forest(random_state: int = 42,
                           contamination: float = 0.1) -> OutlierWrapper:
    """Return an IsolationForest (200 trees) wrapped in OutlierWrapper.

    Parameters
    ----------
    contamination : Expected proportion of anomalies in the *training* set.
        When fit on normal-only data, set to any small value (default 0.1);
        the threshold is only used by ``predict()`` / ``predict_binary()``.
        For ROC / PR evaluation, ``score_samples()`` is used instead and
        this parameter has no effect on those metrics.
    """
    est = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=random_state, n_jobs=-1,
    )
    return OutlierWrapper(est, "IsolationForest")


def build_lof() -> OutlierWrapper:
    """Return a LocalOutlierFactor (novelty mode) wrapped in OutlierWrapper."""
    est = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
    return OutlierWrapper(est, "LOF")


def build_ocsvm() -> OutlierWrapper:
    """Return a One-Class SVM wrapped in OutlierWrapper."""
    est = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    return OutlierWrapper(est, "OneClassSVM")


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict:
    """Compute standard classification metrics for a single model.

    Parameters
    ----------
    name    : model identifier.
    y_true  : ground-truth binary labels (1 = attack, 0 = normal).
    y_pred  : binary predictions.
    y_score : continuous score for ROC / PR computation.

    Returns
    -------
    dict with keys: model, precision, recall, f1, roc_auc, pr_auc.
    """
    return {
        "model"    : name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall"   : round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1"       : round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc"  : round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc"   : round(float(average_precision_score(y_true, y_score)), 4),
    }
