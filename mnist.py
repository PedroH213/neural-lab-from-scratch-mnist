"""Leitura dos arquivos IDX do MNIST."""
import gzip
import struct
import urllib.request
from pathlib import Path
import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def read_idx(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        magic = struct.unpack(">I", stream.read(4))[0]
        if magic == 2051:
            count, rows, cols = struct.unpack(">III", stream.read(12))
            pixels = np.frombuffer(stream.read(), dtype=np.uint8)
            return pixels.reshape(count, rows * cols).astype("float32") / 255
        if magic == 2049:
            count = struct.unpack(">I", stream.read(4))[0]
            labels = np.frombuffer(stream.read(), dtype=np.uint8)
            if len(labels) != count:
                raise ValueError("Quantidade de rótulos inválida")
            return labels.astype("int64")
        raise ValueError(f"Formato IDX desconhecido: {magic}")


def load_mnist(directory="data", download=False):
    directory = Path(directory)
    if download:
        directory.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            path = directory / name
            if not path.exists():
                temporary = path.with_suffix(".part")
                urllib.request.urlretrieve(BASE_URL + name, temporary)
                temporary.replace(path)
    return tuple(read_idx(directory / name) for name in FILES)


if __name__ == "__main__":
    load_mnist(download=True)
