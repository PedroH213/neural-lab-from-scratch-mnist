"""Compara as derivadas manuais com diferenças centrais."""
import numpy as np
from neural import MLP


def main():
    model = MLP(3, 4, 2, seed=7)
    x = np.array([[1., 2., 3.], [0., -1., 2.]])
    y = np.array([0, 1])
    _, analytic = model.loss_and_gradients(x, y)
    epsilon = 1e-5
    errors = []
    for name, parameter in model.parameters.items():
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus, _ = model.loss_and_gradients(x, y)
            parameter[index] = original - epsilon
            minus, _ = model.loss_and_gradients(x, y)
            parameter[index] = original
            numerical = (plus - minus) / (2 * epsilon)
            errors.append(abs(numerical - analytic[name][index]))
    maximum = max(errors)
    print(f"Parâmetros verificados: {len(errors)}")
    print(f"Erro absoluto máximo: {maximum:.3e}")
    if maximum > 1e-6:
        raise SystemExit("Verificação de gradiente falhou")


if __name__ == "__main__":
    main()
