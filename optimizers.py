from dataclasses import dataclass
from math import sqrt
from time import perf_counter

import numpy as np


@dataclass
class Iteration:
    iteration: int
    loss: float
    gradient_norm: float
    gradient_calls: int
    elapsed: float


@dataclass
class OptimizationResult:
    theta: np.ndarray
    history: list[Iteration]
    status: str
    gradient_calls: int


def optimize(
    objective, theta0, method, step_size, *, max_iterations=1000,
    gradient_tolerance=1e-6, beta1=0.9, beta2=0.999, epsilon=1e-8,
):
    """Record diagnostics at the actual iterates, including for NAG."""
    if method not in ("gd", "nag", "adam"):
        raise ValueError(f"Unknown method: {method}")
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if max_iterations < 0 or not np.isfinite(gradient_tolerance) or gradient_tolerance < 0:
        raise ValueError("The update budget and gradient tolerance must be nonnegative")
    if method == "adam" and not (0 <= beta1 < 1 and 0 <= beta2 < 1 and 0 < epsilon < np.inf):
        raise ValueError("Adam requires beta values in [0, 1) and finite positive epsilon")

    start = perf_counter()
    theta = np.array(theta0, dtype=np.float64, copy=True)
    lookahead = None
    t = 1.0
    first_moment = second_moment = 0.0
    history = []
    gradient_calls = 0
    status = "nonfinite"

    with np.errstate(over="ignore", invalid="ignore"):
        for iteration in range(max_iterations + 1):
            if not np.isfinite(theta).all():
                break
            loss, gradient = objective.value_and_gradient(theta)
            gradient_calls += 1
            norm = float(np.linalg.norm(gradient))
            history.append(Iteration(iteration, loss, norm, gradient_calls, perf_counter() - start))
            if not np.isfinite(loss) or not np.isfinite(norm):
                break
            if norm <= gradient_tolerance:
                status = "converged"
                break
            if iteration == max_iterations:
                status = "max_iterations"
                break

            if method == "gd":
                theta -= step_size * gradient
            elif method == "nag":
                if lookahead is None:
                    next_theta = theta - step_size * gradient
                else:
                    if not np.isfinite(lookahead).all():
                        break
                    ahead_gradient = objective.gradient(lookahead)
                    gradient_calls += 1
                    if not np.isfinite(ahead_gradient).all():
                        break
                    next_theta = lookahead - step_size * ahead_gradient
                next_t = (1 + sqrt(1 + 4 * t**2)) / 2
                momentum = (t - 1) / next_t
                lookahead = next_theta + momentum * (next_theta - theta) if momentum else None
                theta, t = next_theta, next_t
            else:
                first_moment = beta1 * first_moment + (1 - beta1) * gradient
                second_moment = beta2 * second_moment + (1 - beta2) * gradient**2
                update = iteration + 1
                corrected_first = first_moment / (1 - beta1**update)
                corrected_second = second_moment / (1 - beta2**update)
                if not np.isfinite(corrected_second).all():
                    break
                theta -= step_size * corrected_first / (np.sqrt(corrected_second) + epsilon)

    return OptimizationResult(theta, history, status, gradient_calls)
