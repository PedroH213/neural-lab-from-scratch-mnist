import unittest
import numpy as np
from neural import MLP
import recording


class RecordingTests(unittest.TestCase):
    def test_snapshot_contains_real_weights_and_predictions(self):
        self.assertTrue(hasattr(recording, "snapshot"), "snapshot ausente")
        model = MLP(4, 3, 2, seed=3)
        x = np.array([[1., 0., 0., 1.]])
        loss, gradients = model.loss_and_gradients(x, np.array([1]))
        frame = recording.snapshot(model, x, np.array([1]), gradients, step=0, epoch=0)
        np.testing.assert_allclose(frame["weights"][0], model.parameters["W1"][:, 0], atol=1e-5)
        np.testing.assert_allclose(frame["samples"][0]["probabilities"], model.predict_proba(x)[0], atol=1e-5)
        self.assertAlmostEqual(frame["loss"], loss, places=5)
