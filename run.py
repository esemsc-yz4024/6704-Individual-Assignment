import argparse
import csv
import platform
from pathlib import Path

import numpy as np
import scipy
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


def reference_loss(objective, initial):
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

    return reference.fun


def scores(split, theta):
    return split.X @ theta[:-1] + theta[-1]


def benchmark(dataset, objective, initial, reference, output):
    fixed_step = 1 / objective.lipschitz_bound()
    candidates = {
        "gd": [0.5 * fixed_step, fixed_step, 2 * fixed_step],
        "nag": [0.5 * fixed_step, fixed_step, 2 * fixed_step],
        "adam": [0.001, 0.003, 0.01],
    }
    validation = dataset.splits["validation"]
    selected = {"gd": fixed_step, "nag": fixed_step}
    sensitivity = []
    for method, rates in candidates.items():
        for rate in rates:
            result = optimize(objective, initial, method, rate)
            final = result.history[-1]
            val_loss = None
            if method == "adam" and result.status != "nonfinite":
                val_loss = float(np.logaddexp(0, -validation.y * scores(validation, result.theta)).mean())
            sensitivity.append({
                "method": method.upper(), "step_size": rate, "status": result.status,
                "updates": final.iteration, "gradient_calls": result.gradient_calls,
                "train_loss": final.loss, "gap": final.loss - reference,
                "gradient_norm": final.gradient_norm, "validation_loss": val_loss,
            })
    adam_trials = [row for row in sensitivity
                   if row["validation_loss"] is not None and np.isfinite(row["validation_loss"])]
    if not adam_trials:
        raise RuntimeError("No finite Adam candidate")
    best_val_loss = min(row["validation_loss"] for row in adam_trials)
    selected["adam"] = min(row["step_size"] for row in adam_trials
                           if row["validation_loss"] <= best_val_loss + 1e-12)

    methods = list(selected)
    for method in methods:
        optimize(objective, initial, method, selected[method])
    runs = {method: [] for method in methods}
    for repeat in range(3):
        for method in methods[repeat:] + methods[:repeat]:
            runs[method].append(optimize(objective, initial, method, selected[method]))

    test = dataset.splits["test"]
    summary, trace = [], []
    for method, repeats in runs.items():
        result = repeats[0]
        final = result.history[-1]
        times = np.median([[row.elapsed for row in run.history] for run in repeats], axis=0)
        accuracy = macro_f1 = None
        if result.status != "nonfinite":
            predictions = np.where(scores(test, result.theta) >= 0, 1, -1)
            accuracy = float(np.mean(predictions == test.y))
            per_class_f1 = []
            for label in (-1, 1):
                predicted = predictions == label
                actual = test.y == label
                per_class_f1.append(2 * np.count_nonzero(predicted & actual) /
                                    (np.count_nonzero(predicted) + np.count_nonzero(actual)))
            macro_f1 = float(np.mean(per_class_f1))
        summary.append({
            "method": method.upper(), "step_size": selected[method], "status": result.status,
            "updates": final.iteration, "gradient_calls": result.gradient_calls,
            "train_loss": final.loss, "gap": final.loss - reference,
            "gradient_norm": final.gradient_norm, "median_ms": 1000 * times[-1],
            "test_accuracy": accuracy, "test_macro_f1": macro_f1,
        })
        for row, time in zip(result.history, times, strict=True):
            trace.append({
                "method": method.upper(), "iteration": row.iteration, "train_loss": row.loss,
                "gap": row.loss - reference, "gradient_norm": row.gradient_norm,
                "gradient_calls": row.gradient_calls, "median_ms": 1000 * time,
            })

    if any(row["gap"] < -1e-12 for row in trace + sensitivity):
        raise RuntimeError("An optimizer reached a loss below the SciPy reference")
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("summary.csv", summary), ("sensitivity.csv", sensitivity), ("convergence.csv", trace)):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    for row in summary:
        print(row)
    plot_convergence(trace, output)


def plot_convergence(trace, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for x, label in (("iteration", "Parameter updates"), ("median_ms", "Median elapsed time (ms)")):
        fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
        for method, style in (("GD", "-"), ("NAG", "--"), ("ADAM", "-.")):
            rows = [row for row in trace if row["method"] == method]
            ax.semilogy([row[x] for row in rows], [max(row["gap"], 1e-14) for row in rows],
                        style, label=method if method != "ADAM" else "Adam")
        ax.set(xlabel=label, ylabel=r"Training objective gap $f(\theta)-f_{\mathrm{ref}}$")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.savefig(output / f"gap_vs_{x}.png", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare optimizers for swimming-style classification.")
    parser.add_argument("--benchmark", type=Path, metavar="OUTPUT_DIR")
    args = parser.parse_args()
    dataset = build_features(DATA_DIR, DATA)
    for name, split in dataset.splits.items():
        print(f"{name}: {split.X.shape}")
    train = dataset.splits["train"]
    objective = LogisticObjective(train.X, train.y, L2_LAMBDA)
    initial = np.zeros(objective.n_parameters)
    reference = reference_loss(objective, initial)
    if args.benchmark is not None:
        benchmark(dataset, objective, initial, reference, args.benchmark)
        return

    fixed_step = 1 / objective.lipschitz_bound()
    # This training check uses one of the planned Adam learning rates.
    for method, step_size in (("gd", fixed_step), ("nag", fixed_step), ("adam", 0.01)):
        result = optimize(objective, initial, method, step_size)
        final = result.history[-1]
        print(
            f"{method.upper()}: {result.status}, step={step_size:.6g}, updates={final.iteration}, "
            f"loss={final.loss:.12f}, gap={final.loss - reference:.3e}, "
            f"gradient={final.gradient_norm:.3e}, calls={result.gradient_calls}"
        )


if __name__ == "__main__":
    main()
