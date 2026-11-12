import csv

import numpy as np
import pytest

from features import build_features
from objective import LogisticObjective
from optimizers import optimize


CHANNELS = [f"{sensor}_{axis}" for sensor in ("ACC", "GYRO") for axis in range(3)]
PERIOD = 1e9 / 30


def write_session(root, swimmer, name, rows):
    path = root / str(swimmer) / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", *CHANNELS, "label"])
        for index, row in enumerate(rows):
            label, level, *time = row
            writer.writerow([time[0] if time else index * PERIOD, *[level] * 6, label])


@pytest.fixture
def data_config():
    return {
        "sampling_hz": 30,
        "channels": CHANNELS,
        "window_rows": 2,
        "timestamp_relative_tolerance": 0.01,
        "label_mapping": {1: -1, 2: 1},
        "std_ddof": 0,
        "swimmers": {"train": [0], "validation": [1], "test": [2]},
    }


def test_windows_preserve_session_and_label_boundaries(tmp_path, data_config):
    write_session(tmp_path, 0, "a.csv", [(1, 1), (1, 3), (1, 999)])
    write_session(tmp_path, 0, "b.csv", [
        (1, 999), (0, 999), (2, 3), (2, 5),
        (6, 0), (6, 0), (1, float("nan")), (1, 5),
        (2, 3, 20 * PERIOD), (2, 5, 22 * PERIOD),
    ])
    for swimmer in (1, 2):
        write_session(tmp_path, swimmer, "a.csv", [(1, 0), (1, 2), (2, 2), (2, 4)])

    dataset = build_features(tmp_path, data_config)
    train = dataset.splits["train"]
    assert train.metadata == [(0, "a.csv", 0), (0, "b.csv", 2)]
    assert train.y.tolist() == [-1, 1]
    np.testing.assert_allclose(train.X, [[-1, 0] * 6, [1, 0] * 6])
    assert dataset.excluded == {
        "partial_windows": 1, "partial_rows": 1, "mixed_label": 1,
        "single_other_label": 1, "invalid": 1, "timing": 1,
    }


def test_standardization_uses_only_training_windows(tmp_path, data_config):
    for swimmer, offset in enumerate((0, 100, 200)):
        write_session(tmp_path, swimmer, "session.csv", [
            (1, offset), (1, offset + 2), (2, offset + 2), (2, offset + 4)
        ])

    dataset = build_features(tmp_path, data_config)

    np.testing.assert_allclose(dataset.mean, [2, 1] * 6)
    np.testing.assert_allclose(dataset.scale, [1, 1] * 6)
    for swimmer, split in enumerate(dataset.splits.values()):
        assert {row[0] for row in split.metadata} == {swimmer}
        assert split.X.shape == (2, 12)
        assert split.X.dtype == np.float64
        assert np.isfinite(split.X).all()
    np.testing.assert_allclose(dataset.splits["validation"].X[0], [99, 0] * 6)
    np.testing.assert_allclose(dataset.splits["test"].X[1], [201, 0] * 6)


def test_rejects_overlapping_swimmer_assignments(tmp_path, data_config):
    data_config["swimmers"]["test"] = [0]
    with pytest.raises(ValueError, match="more than one split"):
        build_features(tmp_path, data_config)


def test_hand_calculation_includes_intercept_regularization():
    objective = LogisticObjective([[1.0], [3.0]], [-1, 1], 0.2)
    theta = np.array([0.0, np.log(3.0)])

    value, gradient = objective.value_and_gradient(theta)
    expected_value = (np.log(4) + np.log(4 / 3)) / 2 + 0.1 * theta[1] ** 2
    np.testing.assert_allclose(value, expected_value)
    np.testing.assert_allclose(gradient, [0, 0.25 + 0.2 * theta[1]], atol=1e-15)
    np.testing.assert_allclose(objective.hessian(theta), [[1.1375, 0.375], [0.375, 0.3875]])
    np.testing.assert_allclose(objective.value(theta), value)
    np.testing.assert_allclose(objective.gradient(theta), gradient)


def test_derivatives_match_central_differences_and_curvature_bounds():
    rng = np.random.default_rng(6704)
    X = rng.normal(size=(20, 4))
    y = rng.choice([-1, 1], size=len(X))
    regularization = 0.01
    objective = LogisticObjective(X, y, regularization)
    theta = rng.normal(size=5)
    perturbations = 1e-5 * np.eye(5)

    numerical_gradient = [
        (objective.value(theta + step) - objective.value(theta - step)) / (2e-5)
        for step in perturbations
    ]
    numerical_hessian = np.column_stack([
        (objective.gradient(theta + step) - objective.gradient(theta - step)) / (2e-5)
        for step in perturbations
    ])
    hessian = objective.hessian(theta)
    np.testing.assert_allclose(objective.gradient(theta), numerical_gradient, atol=1e-9, rtol=0)
    np.testing.assert_allclose(hessian, numerical_hessian, atol=1e-9, rtol=0)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-14, rtol=0)
    eigenvalues = np.linalg.eigvalsh(hessian)
    assert eigenvalues[0] >= regularization - 1e-14
    assert eigenvalues[-1] <= objective.lipschitz_bound() + 1e-14
    direction = rng.normal(size=5)
    lower_bound = (objective.value(theta) + objective.gradient(theta) @ direction
                   + regularization / 2 * (direction @ direction))
    assert objective.value(theta + direction) >= lower_bound


def test_large_logits_are_finite():
    objective = LogisticObjective([[1.0], [1.0]], [-1, 1], 0.01)
    theta = np.array([1000.0, 0.0])
    with np.errstate(over="raise", invalid="raise"):
        value, gradient = objective.value_and_gradient(theta)
        assert value == pytest.approx(5500.0)
        np.testing.assert_allclose(gradient, [10.5, 0.5])
        np.testing.assert_allclose(objective.hessian(theta), 0.01 * np.eye(2))


class Quadratic:
    def value_and_gradient(self, theta):
        return float(theta @ theta), self.gradient(theta)

    def gradient(self, theta):
        return 2 * theta


def test_gd_and_nag_updates_use_the_expected_points():
    initial = np.array([1.0])
    gd = optimize(Quadratic(), initial, "gd", 0.25, max_iterations=3)
    nag = optimize(Quadratic(), initial, "nag", 0.25, max_iterations=3)
    t1 = (1 + np.sqrt(5)) / 2
    t2 = (1 + np.sqrt(1 + 4 * t1**2)) / 2
    expected_nag = (0.25 + (t1 - 1) / t2 * (0.25 - 0.5)) / 2

    assert initial[0] == 1.0
    assert gd.theta[0] == pytest.approx(0.125)
    assert nag.theta[0] == pytest.approx(expected_nag)
    assert nag.history[-1].loss == pytest.approx(expected_nag**2)
    assert nag.history[-1].gradient_norm == pytest.approx(2 * expected_nag)
    assert gd.gradient_calls == 4
    assert nag.gradient_calls == 5


def test_adam_corrects_both_moments():
    result = optimize(
        Quadratic(), [1.0], "adam", 0.25, max_iterations=2,
        beta1=0.5, beta2=0.5, epsilon=1.0,
    )
    expected = 5 / 6 - 0.25 * (16 / 9) / (np.sqrt(86 / 27) + 1)
    assert result.theta[0] == pytest.approx(expected)
    assert result.gradient_calls == 3
    assert result.status == "max_iterations"


def test_optimizer_reports_convergence_and_nonfinite_update():
    converged = optimize(Quadratic(), [1.0], "gd", 0.5)
    assert converged.status == "converged"
    assert converged.history[-1].iteration == 1
    failed = optimize(Quadratic(), [1.0], "gd", 1e308)
    assert failed.status == "nonfinite"
    assert failed.gradient_calls == 1
