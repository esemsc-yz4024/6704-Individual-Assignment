import numpy as np
from scipy.special import expit


class LogisticObjective:
    """L2-regularized logistic regression for labels -1 and +1.

    The final parameter is the intercept, which is included in the penalty.
    """

    def __init__(self, X, y, regularization: float):
        features = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y, dtype=np.float64)
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("X must be a nonempty two-dimensional sample matrix")
        if labels.shape != (len(features),) or not np.isin(labels, (-1, 1)).all():
            raise ValueError("y must contain one label (-1 or +1) per sample")
        if not np.isfinite(features).all():
            raise ValueError("X must contain only finite values")
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be finite and positive")

        design = np.column_stack((features, np.ones(len(features))))
        self._signed_design = design * labels[:, None]
        self._regularization = regularization
        self.n_parameters = design.shape[1]

    def _margins(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.n_parameters,):
            raise ValueError(f"theta must have shape ({self.n_parameters},)")
        return theta, self._signed_design @ theta

    def _value(self, theta, margins):
        penalty = (self._regularization / 2) * (theta @ theta)
        return float(np.logaddexp(0, -margins).mean() + penalty)

    def _gradient(self, theta, margins):
        return -(self._signed_design.T @ expit(-margins)) / len(margins) + self._regularization * theta

    def value(self, theta) -> float:
        return self._value(*self._margins(theta))

    def gradient(self, theta) -> np.ndarray:
        return self._gradient(*self._margins(theta))

    def value_and_gradient(self, theta) -> tuple[float, np.ndarray]:
        theta, margins = self._margins(theta)
        return self._value(theta, margins), self._gradient(theta, margins)

    def hessian(self, theta) -> np.ndarray:
        _, margins = self._margins(theta)
        weights = expit(-margins) * expit(margins)
        design = self._signed_design
        curvature = (design.T @ (weights[:, None] * design)) / len(margins)
        return curvature + self._regularization * np.eye(self.n_parameters)

    def lipschitz_bound(self) -> float:
        # Multiplying rows by labels preserves the design matrix's spectral norm.
        design = self._signed_design
        return float(self._regularization + np.linalg.norm(design, ord=2) ** 2 / (4 * len(design)))
