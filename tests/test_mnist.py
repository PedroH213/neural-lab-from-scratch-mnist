import gzip
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
import mnist


class MnistTests(unittest.TestCase):
    def test_idx_images_are_normalized_and_flattened(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "images.gz"
            path.write_bytes(gzip.compress(struct.pack(">IIII", 2051, 1, 2, 2) + bytes([0, 127, 255, 64])))
            self.assertTrue(hasattr(mnist, "read_idx"), "read_idx ausente")
            images = mnist.read_idx(path)
            self.assertEqual(images.shape, (1, 4))
            np.testing.assert_allclose(images[0], np.array([0, 127, 255, 64]) / 255, atol=1e-7)

    def test_idx_labels_are_integers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.gz"
            path.write_bytes(gzip.compress(struct.pack(">II", 2049, 2) + bytes([3, 8])))
            self.assertTrue(hasattr(mnist, "read_idx"), "read_idx ausente")
            np.testing.assert_array_equal(mnist.read_idx(path), [3, 8])
