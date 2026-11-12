from collections import Counter
import csv
from dataclasses import dataclass
from itertools import count, islice
from pathlib import Path

import numpy as np


SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class FeatureSplit:
    X: np.ndarray
    y: np.ndarray
    metadata: list[tuple[int, str, int]]
    assigned_swimmers: tuple[int, ...]


@dataclass
class FeatureDataset:
    splits: dict[str, FeatureSplit]
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    excluded: Counter
    sessions: int


def _session_windows(path, config, excluded):
    """Yield valid windows on a fixed grid starting at the first data row."""
    channels = config["channels"]
    columns = ["timestamp", *channels, "label"]
    size = config["window_rows"]
    period = 1e9 / config["sampling_hz"]
    tolerance = period * config["timestamp_relative_tolerance"]
    label_mapping = config["label_mapping"]

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if any(header.count(name) != 1 for name in columns):
            raise ValueError(f"Missing or repeated required columns in {path}")
        indices = [header.index(name) for name in columns]

        for start in count(0, size):
            rows = list(islice(reader, size))
            if not rows:
                break
            if len(rows) < size:
                excluded["partial_windows"] += 1
                excluded["partial_rows"] += len(rows)
                break
            if any(len(row) != len(header) for row in rows):
                excluded["invalid"] += 1
                continue
            try:
                values = np.array([[row[index] for index in indices] for row in rows], dtype=np.float64)
            except ValueError:
                excluded["invalid"] += 1
                continue
            if not np.isfinite(values).all():
                excluded["invalid"] += 1
                continue
            if np.any(np.abs(np.diff(values[:, 0]) - period) > tolerance):
                excluded["timing"] += 1
                continue
            labels = values[:, -1]
            first_label = labels[0]
            if not np.all(labels == first_label):
                excluded["mixed_label"] += 1
                continue
            if first_label not in label_mapping:
                excluded["single_other_label"] += 1
                continue

            signals = values[:, 1:-1]
            mean = signals.mean(axis=0)
            std = signals.std(axis=0, ddof=config["std_ddof"])
            features = np.column_stack((mean, std)).ravel()
            if not np.isfinite(features).all():
                excluded["invalid"] += 1
                continue
            yield start, label_mapping[first_label], features


def build_features(data_dir: str | Path, config: dict) -> FeatureDataset:
    """Build swimmer-disjoint splits and standardize them with training statistics."""
    if config["window_rows"] <= 0:
        raise ValueError("Window size must be positive")

    assignments = {}
    for name in SPLIT_NAMES:
        for swimmer in config["swimmers"][name]:
            if swimmer in assignments:
                raise ValueError(f"Swimmer {swimmer} is assigned more than once or to more than one split")
            assignments[swimmer] = name

    paths = list(Path(data_dir).glob("*/*.csv"))
    if not paths:
        raise ValueError(f"No session CSV files in {data_dir}")
    sessions = sorted((int(path.parent.name), path.name, path) for path in paths)
    observed_swimmers = {swimmer for swimmer, _, _ in sessions}
    if observed_swimmers != assignments.keys():
        missing = sorted(assignments.keys() - observed_swimmers)
        unexpected = sorted(observed_swimmers - assignments.keys())
        raise ValueError(f"CSV swimmer IDs differ from the configuration: missing={missing}, unexpected={unexpected}")

    excluded = Counter()
    features = {name: [] for name in SPLIT_NAMES}
    labels = {name: [] for name in SPLIT_NAMES}
    metadata = {name: [] for name in SPLIT_NAMES}
    for swimmer, session, path in sessions:
        name = assignments[swimmer]
        for start, label, feature in _session_windows(path, config, excluded):
            features[name].append(feature)
            labels[name].append(label)
            metadata[name].append((swimmer, session, start))

    for name in SPLIT_NAMES:
        if set(labels[name]) != set(config["label_mapping"].values()):
            raise ValueError(f"Split {name} must contain both target labels")

    train = np.stack(features["train"])
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Training standardization statistics are non-finite")
    scale[scale == 0] = 1.0
    splits = {}
    for name in SPLIT_NAMES:
        X = (np.stack(features[name]) - mean) / scale
        if not np.isfinite(X).all():
            raise ValueError(f"Split {name} contains non-finite standardized features")
        splits[name] = FeatureSplit(
            X, np.array(labels[name], dtype=np.int8), metadata[name],
            tuple(sorted(config["swimmers"][name])),
        )

    feature_names = [f"{channel}_{stat}" for channel in config["channels"] for stat in ("mean", "std")]
    return FeatureDataset(splits, feature_names, mean, scale, excluded, len(sessions))
