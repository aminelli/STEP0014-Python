"""Custom estimators used by the model comparison and persisted artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class RegularizedDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Quadratic discriminant classifier with pooled and spherical shrinkage.

    The class covariance estimate is interpolated with the pooled covariance
    using ``alpha``, then shrunk toward a scaled identity matrix using
    ``gamma``.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 0.05,
        covariance_floor: float = 1e-8,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.covariance_floor = covariance_floor

    def fit(
        self, X: NDArray[Any], y: NDArray[Any]
    ) -> RegularizedDiscriminantAnalysis:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if self.covariance_floor <= 0.0:
            raise ValueError("covariance_floor must be positive.")

        X_checked, y_checked = check_X_y(X, y, dtype=np.float64)
        self.classes_, encoded_targets = np.unique(y_checked, return_inverse=True)
        class_count = self.classes_.size
        if class_count < 2:
            raise ValueError("RDA requires at least two classes.")

        sample_count, feature_count = X_checked.shape
        counts = np.bincount(encoded_targets, minlength=class_count)
        if np.any(counts < 2):
            raise ValueError("RDA requires at least two training samples per class.")

        self.means_ = np.vstack(
            [
                X_checked[encoded_targets == index].mean(axis=0)
                for index in range(class_count)
            ]
        )
        pooled_centered = X_checked - self.means_[encoded_targets]
        pooled_covariance = pooled_centered.T @ pooled_centered / max(
            sample_count - class_count, 1
        )

        identity = np.eye(feature_count)
        self.covariances_ = []
        for index, count in enumerate(counts):
            class_samples = X_checked[encoded_targets == index]
            centered = class_samples - self.means_[index]
            class_covariance = centered.T @ centered / (count - 1)
            covariance = (
                (1.0 - self.alpha) * class_covariance
                + self.alpha * pooled_covariance
            )
            spherical_variance = max(float(np.trace(covariance) / feature_count), 0.0)
            covariance = (
                (1.0 - self.gamma) * covariance
                + self.gamma * spherical_variance * identity
                + self.covariance_floor * identity
            )
            self.covariances_.append(covariance)

        self.priors_ = counts / sample_count
        self.n_features_in_ = feature_count
        self.n_samples_ = sample_count
        return self

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        scores = self._class_scores(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def _class_scores(self, X: NDArray[Any]) -> NDArray[np.float64]:
        check_is_fitted(self, ("classes_", "means_", "covariances_", "priors_"))
        X_checked = check_array(X, dtype=np.float64)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X_checked.shape[1]}."
            )

        scores = np.empty((X_checked.shape[0], self.classes_.size), dtype=np.float64)
        for index, covariance in enumerate(self.covariances_):
            sign, log_determinant = np.linalg.slogdet(covariance)
            if sign <= 0:
                raise ValueError(
                    "A regularized class covariance is not positive definite."
                )
            centered = X_checked - self.means_[index]
            mahalanobis = np.einsum(
                "ij,ij->i",
                centered,
                np.linalg.solve(covariance, centered.T).T,
            )
            scores[:, index] = (
                np.log(self.priors_[index])
                - 0.5 * log_determinant
                - 0.5 * mahalanobis
            )
        return scores
