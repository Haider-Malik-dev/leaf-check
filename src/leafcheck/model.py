"""Classifier on top of the embeddings, and the rule for saying "cannot tell"."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

# Share of good bean photos the tool may turn away as "not like the bean leaves I know".
TURNED_AWAY = 0.02

# Below this probability the two best answers are too close to call.
CONFIDENT = 0.7

NEIGHBOURS = 5


@dataclass(frozen=True)
class Answer:
    label: str
    probability: float
    familiarity: float
    familiar: bool

    @property
    def certain(self) -> bool:
        return self.familiar and self.probability >= CONFIDENT


class LeafModel:
    """Logistic regression, plus the training photos themselves to spot unfamiliar ones.

    A classifier with three answers gives one of them for a photo of a shoe. Comparing a photo
    with its closest training photos catches that.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha

    def fit(self, vectors: np.ndarray, labels: Sequence[str]) -> LeafModel:
        self.known_ = self._unit(vectors)
        self.classifier_ = LogisticRegression(alpha=self.alpha, max_iter=2000)
        self.classifier_.fit(vectors, labels)
        self.limit_ = -1.0
        return self

    def set_limit(self, vectors: np.ndarray) -> LeafModel:
        """Choose the familiarity limit on bean photos that were not used for training."""
        self.limit_ = float(np.quantile(self.familiarity(vectors), TURNED_AWAY))
        return self

    @staticmethod
    def _unit(vectors: np.ndarray) -> np.ndarray:
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def familiarity(self, vectors: np.ndarray) -> np.ndarray:
        """Average cosine similarity to the closest training photos."""
        similar = self._unit(vectors) @ self.known_.T
        return np.sort(similar, axis=1)[:, -NEIGHBOURS:].mean(axis=1)

    def answer(self, vectors: np.ndarray) -> list[Answer]:
        chances = self.classifier_.predict_proba(vectors)
        best = chances.argmax(axis=1)
        return [
            Answer(
                label=str(self.classifier_.classes_[column]),
                probability=float(row[column]),
                familiarity=float(near),
                familiar=bool(near >= self.limit_),
            )
            for row, column, near in zip(chances, best, self.familiarity(vectors), strict=True)
        ]
