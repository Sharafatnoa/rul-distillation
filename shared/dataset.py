"""
Shared data loading and preprocessing for the NASA C-MAPSS turbofan engine dataset.

This is the single source of truth for data ingestion across all group members.
Do NOT modify without full group agreement — changes here affect everyone's results.
"""

from __future__ import annotations  # allows list[str] syntax on Python 3.8+

import os

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Column schema — C-MAPSS raw files have no header; we assign these names.
# Layout: 2 id cols | 3 operating setting cols | 21 sensor cols
# ---------------------------------------------------------------------------
COLUMN_NAMES: list[str] = (
    ["unit", "cycle"]
    + [f"os{i}" for i in range(1, 4)]
    + [f"s{i}" for i in range(1, 22)]
)

VALID_DATASETS: set[str] = {"FD001", "FD002", "FD003", "FD004"}

# Fallback values — real values should always come from config/default.yaml
DEFAULT_WINDOW_SIZE: int = 30
DEFAULT_RUL_CAP: int = 125
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_DROPPED_SENSORS: list[str] = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(config_path: str = "config/default.yaml") -> dict:
    """Load project configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file, relative to the project root.

    Returns:
        Dictionary of configuration key-value pairs.

    Raises:
        FileNotFoundError: If the config file does not exist at the given path.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)
    return config


# ---------------------------------------------------------------------------
# Raw file I/O
# ---------------------------------------------------------------------------


def _read_raw_file(file_path: str) -> pd.DataFrame:
    """Read a raw C-MAPSS text file into a labelled DataFrame.

    Raw files are whitespace-delimited with no header and often have trailing
    whitespace that produces spurious all-NaN columns — these are dropped.

    Args:
        file_path: Path to a C-MAPSS .txt file (train, test, or RUL).

    Returns:
        DataFrame with 26 columns: unit, cycle, os1–os3, s1–s21.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"C-MAPSS data file not found: {file_path}")

    dataframe = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
        engine="python",
    )
    # Drop trailing NaN columns introduced by trailing whitespace in the source files
    dataframe = dataframe.dropna(axis=1, how="all")
    return dataframe


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------


def _drop_low_variance_sensors(
    dataframe: pd.DataFrame,
    dropped_sensors: list[str],
) -> pd.DataFrame:
    """Remove sensor columns that carry near-zero variance across all conditions.

    These sensors show no meaningful degradation signal and were identified via
    group EDA and published literature on C-MAPSS. Keeping them adds noise
    without contributing to RUL prediction accuracy.

    Args:
        dataframe: DataFrame that may contain the sensor columns.
        dropped_sensors: Column names to remove (e.g. ['s1', 's5', 's6']).

    Returns:
        DataFrame with the specified columns removed.
    """
    # Guard against config typos referencing columns that don't exist
    columns_to_drop = [col for col in dropped_sensors if col in dataframe.columns]
    return dataframe.drop(columns=columns_to_drop)


def _get_feature_columns(
    dataframe: pd.DataFrame,
    dropped_sensors: list[str],
) -> list[str]:
    """Return the ordered list of model input feature columns.

    Operating settings os1–os3 are kept: they encode flight condition context,
    which is especially important for multi-condition sub-datasets FD002/FD004.
    The id columns 'unit' and 'cycle' are excluded — they are not features.

    Args:
        dataframe: DataFrame after sensor dropping.
        dropped_sensors: Sensor names that were removed (used to build exclusion set).

    Returns:
        Ordered list of feature column names.
    """
    non_feature_columns = {"unit", "cycle"} | set(dropped_sensors)
    return [col for col in dataframe.columns if col not in non_feature_columns]


# ---------------------------------------------------------------------------
# RUL label computation
# ---------------------------------------------------------------------------


def _compute_rul_labels(train_df: pd.DataFrame, rul_cap: int) -> pd.Series:
    """Compute piecewise-linear RUL labels for every row in the training set.

    RUL = (max cycle observed for that engine unit) - (current cycle).
    Values above rul_cap are clipped down to rul_cap.

    The cap implements the piecewise-linear RUL target that is standard for
    C-MAPSS: engines far from failure are all considered 'equally healthy'
    because early-degradation signals are too weak to be meaningful. Removing
    the cap would let the network waste capacity fitting a flat region.

    Args:
        train_df: Training DataFrame with at least 'unit' and 'cycle' columns.
        rul_cap: Maximum RUL value to allow (125 is the community standard).

    Returns:
        Integer Series of RUL values, index-aligned with train_df.
    """
    max_cycle_per_unit = train_df.groupby("unit")["cycle"].max()
    # Map each row's unit ID to that unit's end-of-life cycle count
    end_of_life_cycle = train_df["unit"].map(max_cycle_per_unit)
    raw_rul = end_of_life_cycle - train_df["cycle"]
    return raw_rul.clip(upper=rul_cap)


# ---------------------------------------------------------------------------
# Windowing helpers
# ---------------------------------------------------------------------------


def _build_train_windows(
    unit_df: pd.DataFrame,
    feature_columns: list[str],
    rul_series: pd.Series,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate all sliding window samples from one engine unit's time series.

    A window of length `window_size` is slid one step at a time over the unit's
    cycles (sorted ascending). The RUL label for each window is taken from the
    last (most degraded) cycle in that window. Windows that would extend before
    the first observed cycle are skipped — the unit hasn't accumulated enough
    history to fill a window yet.

    Args:
        unit_df: Rows for a single engine unit, sorted by cycle ascending.
        feature_columns: Feature column names to include in each window.
        rul_series: RUL values for the full training set, index-aligned with unit_df.
        window_size: Number of consecutive time steps per window.

    Returns:
        Tuple of:
            windows: Float32 array of shape (n_windows, window_size, n_features).
            labels: Float32 array of shape (n_windows,) with RUL at window end.
    """
    feature_array = unit_df[feature_columns].values.astype(np.float32)
    rul_array = rul_series.loc[unit_df.index].values.astype(np.float32)

    n_cycles = len(feature_array)
    if n_cycles < window_size:
        # Unit is too short to produce even one full window — return empty arrays
        n_features = len(feature_columns)
        return (
            np.empty((0, window_size, n_features), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    windows = []
    labels = []
    for start_idx in range(n_cycles - window_size + 1):
        end_idx = start_idx + window_size
        windows.append(feature_array[start_idx:end_idx])
        # Label = RUL at the final (most recent) cycle of the window
        labels.append(rul_array[end_idx - 1])

    return (
        np.array(windows, dtype=np.float32),
        np.array(labels, dtype=np.float32),
    )


def _build_test_window(
    unit_df: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
) -> np.ndarray:
    """Extract a single fixed-length window from a test unit's last cycles.

    The C-MAPSS test files end at the engine's last observed cycle before
    failure — so the last cycle always corresponds to the provided ground-truth
    RUL. We take the final `window_size` cycles as the model input.

    If the unit has fewer than `window_size` cycles, we zero-pad at the FRONT.
    Front-padding preserves temporal order: the most recent (most informative)
    cycles always occupy the end of the window, exactly where the model expects
    the highest-degradation signal.

    Args:
        unit_df: Rows for a single test engine unit, sorted by cycle ascending.
        feature_columns: Feature column names to include.
        window_size: Required number of time steps in the output window.

    Returns:
        Float32 array of shape (window_size, n_features).
    """
    feature_array = unit_df[feature_columns].values.astype(np.float32)
    n_cycles, n_features = feature_array.shape

    if n_cycles >= window_size:
        return feature_array[-window_size:]

    # Front-pad with zeros so the window ends at the last observed cycle
    front_padding = np.zeros((window_size - n_cycles, n_features), dtype=np.float32)
    return np.vstack([front_padding, feature_array])


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------


def preprocess_cmapss(
    data_dir: str,
    fd_dataset: str,
    dropped_sensors: list[str],
    window_size: int,
    rul_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """Run the full C-MAPSS preprocessing pipeline for one sub-dataset.

    Processing steps (in order):
      1. Load raw train / test / ground-truth RUL text files.
      2. Drop low-variance sensors.
      3. Compute piecewise-linear RUL labels for the training set.
      4. Fit MinMaxScaler on training features only, then apply to both splits.
         Fitting on test would constitute data leakage — the model must never
         see test-set statistics during training.
      5. Build all sliding-window samples from the training set.
      6. Extract one last-window sample per engine unit from the test set,
         pairing each with its ground-truth RUL value.

    Args:
        data_dir: Directory containing the raw C-MAPSS .txt files.
        fd_dataset: Sub-dataset to load: 'FD001', 'FD002', 'FD003', or 'FD004'.
        dropped_sensors: List of sensor column names to exclude.
        window_size: Number of consecutive cycles per input window.
        rul_cap: Maximum RUL value for piecewise-linear clipping.

    Returns:
        Tuple of:
            train_windows: Float32 array (n_train_windows, window_size, n_features).
            train_labels:  Float32 array (n_train_windows,).
            test_windows:  Float32 array (n_test_units, window_size, n_features).
            test_labels:   Float32 array (n_test_units,) — ground-truth RUL values.
            scaler:        Fitted MinMaxScaler (retain for inference / inverse transforms).

    Raises:
        ValueError: If fd_dataset is not one of the four valid identifiers.
        FileNotFoundError: If any required raw data file is missing from data_dir.
    """
    if fd_dataset not in VALID_DATASETS:
        raise ValueError(
            f"fd_dataset must be one of {sorted(VALID_DATASETS)}, got '{fd_dataset}'"
        )

    train_file = os.path.join(data_dir, f"train_{fd_dataset}.txt")
    test_file = os.path.join(data_dir, f"test_{fd_dataset}.txt")
    rul_file = os.path.join(data_dir, f"RUL_{fd_dataset}.txt")

    raw_train_df = _read_raw_file(train_file)
    raw_test_df = _read_raw_file(test_file)
    # Ground-truth RUL file has one value per test engine unit, no header
    rul_ground_truth = pd.read_csv(rul_file, header=None, names=["rul"])["rul"]

    train_df = _drop_low_variance_sensors(raw_train_df, dropped_sensors)
    test_df = _drop_low_variance_sensors(raw_test_df, dropped_sensors)
    feature_columns = _get_feature_columns(train_df, dropped_sensors)

    # Compute RUL before normalisation — labels are derived from 'cycle', not features
    train_rul_series = _compute_rul_labels(train_df, rul_cap)

    # Fit scaler ONLY on training data, then apply the same transform to test
    scaler = MinMaxScaler()
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
    test_df[feature_columns] = scaler.transform(test_df[feature_columns])

    # --- Training windows (all sliding windows over every engine unit) ---
    all_train_windows: list[np.ndarray] = []
    all_train_labels: list[np.ndarray] = []

    for _unit_id, unit_group in train_df.groupby("unit"):
        unit_sorted = unit_group.sort_values("cycle")
        unit_windows, unit_labels = _build_train_windows(
            unit_df=unit_sorted,
            feature_columns=feature_columns,
            rul_series=train_rul_series,
            window_size=window_size,
        )
        if len(unit_windows) > 0:
            all_train_windows.append(unit_windows)
            all_train_labels.append(unit_labels)

    train_windows = np.concatenate(all_train_windows, axis=0)
    train_labels = np.concatenate(all_train_labels, axis=0)

    # --- Test windows (one window per engine unit, paired with ground-truth RUL) ---
    all_test_windows: list[np.ndarray] = []

    for _unit_id, unit_group in test_df.groupby("unit"):
        unit_sorted = unit_group.sort_values("cycle")
        test_window = _build_test_window(
            unit_df=unit_sorted,
            feature_columns=feature_columns,
            window_size=window_size,
        )
        all_test_windows.append(test_window)

    test_windows = np.array(all_test_windows, dtype=np.float32)
    test_labels = rul_ground_truth.values.astype(np.float32)

    return train_windows, train_labels, test_windows, test_labels, scaler


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class CMAPSSDataset(Dataset):
    """PyTorch Dataset wrapping pre-processed C-MAPSS sliding window samples.

    Each item is a (window_tensor, rul_label) pair:
      - window_tensor: shape (window_size, n_features), dtype float32
      - rul_label:     scalar float32 RUL value

    Args:
        windows: Float32 numpy array of shape (n_samples, window_size, n_features).
        labels:  Float32 numpy array of shape (n_samples,).
    """

    def __init__(self, windows: np.ndarray, labels: np.ndarray) -> None:
        """Store windows and labels as GPU-transferable tensors.

        Args:
            windows: Numpy array (n_samples, window_size, n_features).
            labels:  Numpy array (n_samples,) of RUL targets.
        """
        self.window_tensors: torch.Tensor = torch.from_numpy(windows)   # (N, T, F)
        self.label_tensors: torch.Tensor = torch.from_numpy(labels)     # (N,)

    def __len__(self) -> int:
        """Return the number of samples in this dataset.

        Returns:
            Integer sample count.
        """
        return len(self.label_tensors)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch the window and label at position `index`.

        Args:
            index: Integer position in the dataset.

        Returns:
            Tuple of (window_tensor, rul_label):
                window_tensor — shape (window_size, n_features), float32.
                rul_label     — scalar float32 tensor.
        """
        return self.window_tensors[index], self.label_tensors[index]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def get_dataloaders(
    config_path: str = "config/default.yaml",
) -> tuple[DataLoader, DataLoader, MinMaxScaler]:
    """Build train and test DataLoaders — the main entry point for all experiments.

    Reads config, runs the full preprocessing pipeline, and returns ready-to-use
    DataLoader objects. Typical usage in an experiment script::

        train_loader, test_loader, scaler = get_dataloaders()
        for windows, labels in train_loader:
            ...

    Args:
        config_path: Path to the YAML config file. Defaults to 'config/default.yaml'.

    Returns:
        Tuple of:
            train_loader: DataLoader yielding (window, rul) batches, shuffled.
            test_loader:  DataLoader yielding (window, rul) batches, not shuffled.
            scaler:       MinMaxScaler fitted on training data only.
                          Useful for inverse-transforming model predictions back
                          to the original RUL scale if needed.
    """
    config = load_config(config_path)

    random_seed: int = config.get("random_seed", DEFAULT_RANDOM_SEED)
    window_size: int = config.get("window_size", DEFAULT_WINDOW_SIZE)
    rul_cap: int = config.get("rul_cap", DEFAULT_RUL_CAP)
    batch_size: int = config.get("batch_size", DEFAULT_BATCH_SIZE)
    dropped_sensors: list[str] = config.get("dropped_sensors", DEFAULT_DROPPED_SENSORS)
    data_dir: str = config.get("data_dir", "data/raw")
    fd_dataset: str = config.get("fd_dataset", "FD001")

    # Fix all randomness sources so results are reproducible across group members
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    train_windows, train_labels, test_windows, test_labels, scaler = preprocess_cmapss(
        data_dir=data_dir,
        fd_dataset=fd_dataset,
        dropped_sensors=dropped_sensors,
        window_size=window_size,
        rul_cap=rul_cap,
    )

    train_dataset = CMAPSSDataset(windows=train_windows, labels=train_labels)
    test_dataset = CMAPSSDataset(windows=test_windows, labels=test_labels)

    def seed_worker(worker_id: int) -> None:
        """Seed each DataLoader worker so multi-process loading is reproducible.

        Args:
            worker_id: Integer worker index assigned by PyTorch.
        """
        np.random.seed(random_seed + worker_id)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Order must match the ground-truth RUL file (one row per unit)
        worker_init_fn=seed_worker,
    )

    return train_loader, test_loader, scaler
