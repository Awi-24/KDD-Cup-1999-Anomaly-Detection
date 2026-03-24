"""Data loading and splitting utilities for the KDD Cup 1999 project."""

import pathlib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# KDD Cup 1999 column schema (41 features + label + difficulty_level)
# ---------------------------------------------------------------------------
COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    c for c in COLUMNS
    if c not in CATEGORICAL_FEATURES + ["label", "difficulty_level"]
]

# ---------------------------------------------------------------------------
# Attack → meta-class mapping (5 classes)
# ---------------------------------------------------------------------------
_DOS   = {"back","land","neptune","pod","smurf","teardrop",
           "apache2","udpstorm","processtable","mailbomb"}
_PROBE = {"ipsweep","nmap","portsweep","satan","mscan","saint"}
_R2L   = {"ftp_write","guess_passwd","imap","multihop","phf","spy",
           "warezclient","warezmaster","sendmail","named",
           "snmpgetattack","snmpguess","xlock","xsnoop","httptunnel"}
_U2R   = {"buffer_overflow","loadmodule","perl","rootkit",
           "sqlattack","xterm","ps"}


def map_to_meta_class(label: str) -> str:
    """Map a raw KDD label to one of 5 meta-classes."""
    clean = label.rstrip(".")
    if clean == "normal":  return "normal"
    if clean in _DOS:      return "DoS"
    if clean in _PROBE:    return "Probe"
    if clean in _R2L:      return "R2L"
    if clean in _U2R:      return "U2R"
    return "DoS"           # default for unseen labels


def load_raw(data_dir: str | pathlib.Path) -> pd.DataFrame:
    """Load the raw KDD Cup CSV and attach column names.

    Parameters
    ----------
    data_dir : directory that is (or contains) the kagglehub download.

    Returns
    -------
    pd.DataFrame with COLUMNS applied.
    """
    data_dir = pathlib.Path(data_dir)
    candidates = (list(data_dir.rglob("kddcup.data_10_percent_corrected"))
                  or list(data_dir.rglob("*.data*")))
    if not candidates:
        raise FileNotFoundError(f"No KDD data file found under {data_dir}.")
    path = candidates[0]
    df   = pd.read_csv(path, header=None)
    # Handle files with or without difficulty_level column
    if df.shape[1] == len(COLUMNS):
        df.columns = COLUMNS
    elif df.shape[1] == len(COLUMNS) - 1:
        df.columns = COLUMNS[:-1]
        df["difficulty_level"] = 0
    else:
        raise ValueError(f"Unexpected column count: {df.shape[1]}")
    return df


def load_processed(processed_dir: str | pathlib.Path):
    """Load pre-processed train/test parquet splits.

    Returns
    -------
    (X_train, X_test, y_train, y_test) as DataFrame / Series.
    """
    processed_dir = pathlib.Path(processed_dir)
    train = pd.read_parquet(processed_dir / "train.parquet")
    test  = pd.read_parquet(processed_dir / "test.parquet")
    feat_cols = [c for c in train.columns
                 if c not in ("label", "meta_class", "is_attack")]
    return (train[feat_cols], test[feat_cols],
            train["is_attack"], test["is_attack"])


def stratified_split(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) from a stratified split."""
    tr, te = train_test_split(
        df, test_size=test_size, stratify=df[target],
        random_state=random_state,
    )
    return tr.reset_index(drop=True), te.reset_index(drop=True)
