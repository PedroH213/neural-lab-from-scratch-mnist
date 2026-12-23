"""Dados serializáveis para reprodução do treinamento."""
import numpy as np


def rounded(array):
    return np.round(array, 6).tolist()


def snapshot(model, x, y, gradients, step, epoch):
    probabilities = model.predict_proba(x)
    loss, _ = model.loss_and_gradients(x, y)
    return {
        "step": step,
        "epoch": epoch,
        "loss": round(loss, 6),
        "accuracy": round(float(np.mean(probabilities.argmax(axis=1) == y)), 6),
        "gradient_norm": round(float(np.sqrt(sum(np.sum(g * g) for g in gradients.values()))), 6),
        "weights": rounded(model.parameters["W1"][:, :6].T),
        "output_weights": rounded(model.parameters["W2"].T),
        "samples": [
            {"label": int(y[i]), "pixels": np.rint(x[i] * 255).astype("uint8").tolist(),
             "probabilities": rounded(probabilities[i])}
            for i in range(min(12, len(x)))
        ],
    }
