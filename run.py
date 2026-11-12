from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from features import build_features
from objective import LogisticObjective
from optimizers import optimize

DATA_DIR = Path(__file__).resolve().parent / "data" / "processed_30hz_relabeled"
DATA = {
    "sampling_hz": 30,
    "channels": ["ACC_0", "ACC_1", "ACC_2", "GYRO_0", "GYRO_1", "GYRO_2"],
    "window_rows": 120,
    "timestamp_relative_tolerance": 0.01,
    "label_mapping": {1: -1, 2: 1},
    "std_ddof": 0,
    "swimmers": {
        "train": [1, 3, 4, 5, 6, 8, 9, 11, 13, 16, 17, 18, 19, 22, 24, 25, 27, 28, 30, 32, 34, 35, 37, 38],
        "validation": [7, 10, 12, 14, 23, 33, 36, 39],
        "test": [0, 2, 15, 20, 21, 26, 29, 31],
    },
}
L2_LAMBDA = 0.01
REFERENCE_GRADIENT_TOLERANCE = 1e-8


def main():
    dataset = build_features(DATA_DIR, DATA)
    for name, split in dataset.splits.items():
        print(f"{name}: {split.X.shape}")

    train = dataset.splits["train"]
    objective = LogisticObjective(train.X, train.y, L2_LAMBDA)
    initial = np.zeros(objective.n_parameters)
    reference = minimize(
        objective.value_and_gradient,
        initial,
        jac=True,
        hess=objective.hessian,
        method="trust-exact",
        options={"gtol": 1e-10},
    )
    residual = np.linalg.norm(objective.gradient(reference.x))
    if not np.isfinite(reference.fun) or not residual <= REFERENCE_GRADIENT_TOLERANCE:
        raise RuntimeError(f"Reference solve failed the gradient check: {reference.message}")
    print(f"Training reference loss: {reference.fun:.15f}")
    print(f"Reference gradient norm: {residual:.3e}")

    fixed_step = 1 / objective.lipschitz_bound()
    # This training check uses one of the planned Adam learning rates.
    for method, step_size in (("gd", fixed_step), ("nag", fixed_step), ("adam", 0.01)):
        result = optimize(objective, initial, method, step_size)
        final = result.history[-1]
        print(
            f"{method.upper()}: {result.status}, step={step_size:.6g}, updates={final.iteration}, "
            f"loss={final.loss:.12f}, gap={final.loss - reference.fun:.3e}, "
            f"gradient={final.gradient_norm:.3e}, calls={result.gradient_calls}"
        )


if __name__ == "__main__":
    main()
