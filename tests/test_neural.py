import unittest
import numpy as np
import neural


class NeuralTests(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        self.assertTrue(hasattr(neural, "MLP"), "MLP ausente")
        model = neural.MLP(3, 4, 2, seed=7)
        p = model.predict_proba(np.array([[1., 2., 3.], [0., -1., 2.]]))
        self.assertEqual(p.shape, (2, 2))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertTrue(np.all(p >= 0))

    def test_gradients_match_central_differences(self):
        self.assertTrue(hasattr(neural, "MLP"), "MLP ausente")
        model = neural.MLP(3, 4, 2, seed=7)
        x = np.array([[1., 2., 3.], [0., -1., 2.]])
        y = np.array([0, 1])
        _, gradients = model.loss_and_gradients(x, y)
        for name, parameter in model.parameters.items():
            for index in np.ndindex(parameter.shape):
                old = parameter[index]
                parameter[index] = old + 1e-5
                plus, _ = model.loss_and_gradients(x, y)
                parameter[index] = old - 1e-5
                minus, _ = model.loss_and_gradients(x, y)
                parameter[index] = old
                self.assertAlmostEqual(gradients[name][index], (plus-minus)/2e-5, places=6)

    def test_sgd_reduces_loss(self):
        self.assertTrue(hasattr(neural, "MLP"), "MLP ausente")
        model = neural.MLP(2, 5, 2, seed=4)
        x = np.array([[1., 0.], [0., 1.]])
        y = np.array([0, 1])
        before, gradients = model.loss_and_gradients(x, y)
        model.step(gradients, 0.05)
        after, _ = model.loss_and_gradients(x, y)
        self.assertLess(after, before)
