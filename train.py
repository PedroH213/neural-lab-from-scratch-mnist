"""Treina a MLP e exporta uma reprodução estática."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
from pathlib import Path
import numpy as np
from mnist import load_mnist
from neural import MLP
from recording import snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("Épocas, lote e taxa devem ser positivos")
    x, y, test_x, test_y = load_mnist(download=args.download)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(y))
    validation = order[:1000]
    train = order[1000:]
    vx, vy = x[validation], y[validation]
    model = MLP(784, 64, 10, seed=42)
    model.parameters = {k: v.astype("float32") for k, v in model.parameters.items()}
    frames = []
    step = 0
    batches = (len(train) + args.batch_size - 1) // args.batch_size
    interval = max(1, batches // 4)
    _, gradients = model.loss_and_gradients(x[train[:args.batch_size]], y[train[:args.batch_size]])
    frames.append(snapshot(model, vx, vy, gradients, 0, 0))
    for epoch in range(1, args.epochs + 1):
        shuffled = rng.permutation(train)
        for start in range(0, len(train), args.batch_size):
            batch = shuffled[start:start + args.batch_size]
            _, gradients = model.loss_and_gradients(x[batch], y[batch])
            model.step(gradients, args.learning_rate)
            step += 1
            if step % interval == 0 or start + args.batch_size >= len(train):
                frame = snapshot(model, vx, vy, gradients, step, step / batches)
                frames.append(frame)
        print(f"Época {epoch}: perda {frames[-1]['loss']:.4f}, acurácia {frames[-1]['accuracy']:.2%}", flush=True)
    test_p = model.predict_proba(test_x)
    test_accuracy = float(np.mean(test_p.argmax(axis=1) == test_y))
    output = {
        "metadata": {"dataset": "MNIST", "architecture": [784, 64, 10],
                     "train_size": len(train), "validation_size": len(validation),
                     "test_size": len(test_y), "test_accuracy": round(test_accuracy, 6),
                     "epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "seed": 42},
        "frames": frames,
    }
    Path("web").mkdir(exist_ok=True)
    Path("web/data.js").write_text("window.TRAINING_DATA=" + json.dumps(output, separators=(",", ":")) + ";\n", encoding="utf-8")
    Path("artifacts").mkdir(exist_ok=True)
    np.savez_compressed("artifacts/model.npz", **model.parameters)
    print(f"Teste MNIST: {test_accuracy:.2%}. {len(frames)} quadros em web/data.js")


if __name__ == "__main__":
    main()
