import numpy as np
import pytest
import torch
from sklearn.base import clone

from torch_mlp import TorchMLPClassifier


@pytest.fixture
def xor():
    """Labels that no linear model can separate."""
    X = np.random.default_rng(0).uniform(-1, 1, size=(1200, 2))
    y = np.where(X[:, 0] * X[:, 1] > 0, ">50K", "<=50K")
    return X[:1000], y[:1000], X[1000:], y[1000:]


def test_learns_a_nonlinear_boundary(xor):
    X, y, X_test, y_test = xor
    model = TorchMLPClassifier(learning_rate=0.01, batch_size=64).fit(X, y)
    assert (model.predict(X_test) == y_test).mean() > 0.9


def test_probabilities_follow_the_class_order(xor):
    X, y, X_test, _ = xor
    model = TorchMLPClassifier(max_epochs=2).fit(X, y)
    probabilities = model.predict_proba(X_test)
    assert model.classes_.tolist() == ["<=50K", ">50K"]
    assert probabilities.shape == (200, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-6)


def test_the_seed_fixes_the_result_and_leaves_global_state_alone(xor):
    X, y, X_test, _ = xor
    model = TorchMLPClassifier(max_epochs=3, random_state=1)
    state = torch.get_rng_state()
    first = clone(model).fit(X, y).predict_proba(X_test)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(first, clone(model).fit(X, y).predict_proba(X_test))
    other = clone(model).set_params(random_state=2).fit(X, y).predict_proba(X_test)
    assert not np.array_equal(first, other)


def test_early_stopping_restores_the_best_epoch():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 20)), rng.integers(0, 2, 300)
    settings = {"learning_rate": 0.02, "batch_size": 32, "dropout": 0.0}
    stopped = TorchMLPClassifier(patience=3, **settings).fit(X, y)
    assert len(stopped.validation_losses_) == stopped.best_epoch_ + 1 + 3

    # Ending the run at the best epoch must give the same weights.
    exact = TorchMLPClassifier(max_epochs=stopped.best_epoch_ + 1, **settings).fit(X, y)
    np.testing.assert_array_equal(stopped.predict_proba(X), exact.predict_proba(X))


def test_rejects_more_than_two_classes():
    with pytest.raises(ValueError, match="expected 2 classes"):
        TorchMLPClassifier().fit(np.zeros((30, 2)), [0, 1, 2] * 10)
