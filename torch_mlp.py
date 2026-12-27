"""A small feed-forward network that behaves like a scikit-learn classifier.

Following the scikit-learn estimator contract lets the network share the same
Pipeline and GridSearchCV as the other models, so no model gets a different
preprocessing or tuning procedure.
"""

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier trained with Adam, dropout and early stopping."""

    def __init__(
        self,
        hidden_sizes=(64, 32),
        dropout=0.2,
        learning_rate=1e-3,
        batch_size=256,
        max_epochs=60,
        patience=6,
        validation_fraction=0.1,
        random_state=0,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"expected 2 classes, got {len(self.classes_)}")
        target = encoded.astype(np.float32)

        # Early stopping needs rows the optimizer never sees. They come out of
        # the training data, so the test set stays untouched.
        X_fit, X_val, y_fit, y_val = train_test_split(
            X,
            target,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=target,
        )
        X_fit, X_val = torch.from_numpy(X_fit), torch.from_numpy(X_val)
        y_fit, y_val = torch.from_numpy(y_fit), torch.from_numpy(y_val)

        # fork_rng keeps the seed local, so fitting does not change the
        # caller's random state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state)
            self.network_ = self._build(X.shape[1])
            self._train(X_fit, y_fit, X_val, y_val)
        return self

    def predict_proba(self, X):
        self.network_.eval()
        with torch.no_grad():
            logits = self.network_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        positive = torch.sigmoid(logits.squeeze(1)).numpy()
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]

    def _build(self, n_features):
        layers = []
        width = n_features
        for size in self.hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        # The last layer returns a logit. BCEWithLogitsLoss applies the sigmoid
        # itself, which is numerically safer than a sigmoid followed by BCELoss.
        layers.append(nn.Linear(width, 1))
        return nn.Sequential(*layers)

    def _train(self, X_fit, y_fit, X_val, y_val):
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)
        self.validation_losses_ = []
        best_loss, best_weights = float("inf"), None

        for epoch in range(self.max_epochs):
            self.network_.train()
            for batch in torch.randperm(len(X_fit)).split(self.batch_size):
                optimizer.zero_grad()
                loss_fn(self.network_(X_fit[batch]).squeeze(1), y_fit[batch]).backward()
                optimizer.step()

            self.network_.eval()
            with torch.no_grad():
                loss = loss_fn(self.network_(X_val).squeeze(1), y_val).item()
            self.validation_losses_.append(loss)

            if loss < best_loss:
                best_loss, self.best_epoch_ = loss, epoch
                best_weights = copy.deepcopy(self.network_.state_dict())
            elif epoch - self.best_epoch_ >= self.patience:
                break

        # Training runs past the best epoch by design, so roll back to it.
        self.network_.load_state_dict(best_weights)
