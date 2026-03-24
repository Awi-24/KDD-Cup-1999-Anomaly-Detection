"""Feature encoding and scaling pipelines for KDD Cup 1999."""

import pathlib
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from src.data_utils import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted ColumnTransformer (OrdinalEncoder + StandardScaler).

    Returns
    -------
    sklearn ColumnTransformer that outputs a pandas DataFrame.
    """
    cat_pipe = Pipeline([
        ("enc", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    num_pipe = Pipeline([("scaler", StandardScaler())])
    ct = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("num", num_pipe, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def fit_transform_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple:
    """Fit the preprocessor on train, transform both splits.

    Parameters
    ----------
    train_df, test_df : DataFrames with raw feature columns.
    preprocessor      : Pre-built (unfitted) transformer; builds default if None.

    Returns
    -------
    (X_train, X_test, fitted_preprocessor)
    """
    if preprocessor is None:
        preprocessor = build_preprocessor()
    cols    = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X_train = preprocessor.fit_transform(train_df[cols])
    X_test  = preprocessor.transform(test_df[cols])
    return X_train, X_test, preprocessor


def save_preprocessor(preprocessor: ColumnTransformer,
                      path: str | pathlib.Path) -> None:
    """Persist a fitted preprocessor via joblib."""
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str | pathlib.Path) -> ColumnTransformer:
    """Load a persisted preprocessor from disk."""
    return joblib.load(path)
