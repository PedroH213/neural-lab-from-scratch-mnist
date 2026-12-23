"""Rede neural com diferenciação manual."""
import numpy as np


class MLP:
    def __init__(self, inputs, hidden, classes, seed=0):
        rng = np.random.default_rng(seed)
        self.parameters = {
            "W1": (rng.standard_normal((inputs, hidden)) * np.sqrt(2 / inputs)).astype("float32"),
            "b1": np.zeros(hidden, dtype="float32"),
            "W2": (rng.standard_normal((hidden, classes)) * np.sqrt(2 / hidden)).astype("float32"),
            "b2": np.zeros(classes, dtype="float32"),
        }
        # Float64 permite verificar diferenças finitas com precisão.
        self.parameters = {k: v.astype("float64") for k, v in self.parameters.items()}

    def _forward(self, x):
        w = self.parameters
        z1 = x @ w["W1"] + w["b1"]
        a1 = np.maximum(z1, 0)
        logits = a1 @ w["W2"] + w["b2"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return z1, a1, log_p

    def predict_proba(self, x):
        return np.exp(self._forward(x)[2])

    def loss_and_gradients(self, x, y):
        z1, a1, log_p = self._forward(x)
        n = len(y)
        loss = -log_p[np.arange(n), y].mean()
        d2 = np.exp(log_p)
        d2[np.arange(n), y] -= 1
        d2 /= n
        d1 = (d2 @ self.parameters["W2"].T) * (z1 > 0)
        return float(loss), {
            "W1": x.T @ d1, "b1": d1.sum(axis=0),
            "W2": a1.T @ d2, "b2": d2.sum(axis=0),
        }

    def step(self, gradients, learning_rate):
        for name, parameter in self.parameters.items():
            parameter -= learning_rate * gradients[name]
