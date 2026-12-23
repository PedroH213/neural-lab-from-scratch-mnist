# Neural Lab

## 🌐 Visualizador online

[**Abrir Neural Lab no Netlify**](https://resilient-gelato-9fbfe2.netlify.app)

O endereço foi criado por uma publicação temporária do Netlify. O acesso pode exigir que o proprietário ative a publicação permanente.

**Uma rede neural implementada do zero, com backpropagation verificável e visualização interativa do treinamento.**

![Prévia do visualizador](web/preview.png)

| Conjunto de teste | Arquitetura | Verificação numérica |
| --- | --- | --- |
| **93,56%** de acurácia | **784 → 64 → 10** | **2,46 × 10⁻¹¹** de erro absoluto máximo |

Uma MLP implementada em Python com NumPy, treinada no MNIST. O visualizador reproduz registros reais do treino e funciona diretamente no navegador.

## Abrir o painel

Abra [web/index.html](web/index.html) no navegador. A página começa no último quadro. Use ▶ para reproduzir desde o início ou arraste a linha do tempo. Os botões alternam a métrica e o neurônio exibido. Selecione um dígito para consultar suas probabilidades.

## Reproduzir o treino

Requer Python 3.10+ e NumPy. Na raiz do projeto, execute

```powershell
python -m pip install -r requirements.txt
python train.py --download
python gradient_check.py
python -m unittest discover -s tests
```

O download vem do [repositório público do MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/). O treino grava `web/data.js` e `artifacts/model.npz`. Para reutilizar os arquivos locais, execute `python train.py`. É possível alterar `--epochs`, `--batch-size` e `--learning-rate`.

## Resultado registrado

O treino incluído usa 59.000 imagens, 1.000 para validação e 10.000 para teste. Foram 3 épocas, lotes de 128 e taxa de aprendizado 0,08. A acurácia final no teste foi 93,56%. O painel contém 16 quadros. A perda e a acurácia são calculadas sobre a validação fixa. A norma do gradiente corresponde ao lote usado na atualização imediatamente anterior ao quadro, ou ao primeiro lote antes da atualização no quadro inicial. Os mapas mostram seis dos 64 neurônios da primeira camada, com escala de cor fixa entre quadros. O arquivo de pesos finais contém todos os parâmetros.

## Matemática

Cada linha de X contém 784 pixels normalizados para [0, 1]. Para um lote de N exemplos, a passagem direta é

```text
Z1 = X W1 + b1
A1 = max(0, Z1)
Z2 = A1 W2 + b2
P_ij = exp(Z2_ij) / sum_k exp(Z2_ik)
L = -(1/N) sum_i log(P_i,yi)
```

W1 tem dimensão 784 × 64 e W2 tem dimensão 64 × 10. O código calcula log-softmax subtraindo o maior logit de cada linha para evitar overflow. Essa subtração preserva as probabilidades.

```mermaid
flowchart LR
    X["Entrada · 784 pixels"] --> L1["Camada linear · 64"]
    L1 --> R["ReLU"]
    R --> L2["Camada linear · 10"]
    L2 --> S["Softmax"]
    S --> C["Entropia cruzada"]
    C -. "Gradientes" .-> L2
    L2 -. "Regra da cadeia" .-> R
    R -. "Gradientes" .-> L1
```

Para cada exemplo, a derivada da entropia cruzada em relação aos logits é a diferença entre a distribuição prevista e o vetor da classe correta. Dividir por N fornece o gradiente da perda média. Pela regra da cadeia,

```text
D2 = (P - one_hot(y)) / N
dW2 = A1ᵀ D2
db2 = soma das linhas de D2
D1 = (D2 W2ᵀ) * 1[Z1 > 0]
dW1 = Xᵀ D1
db1 = soma das linhas de D1
W ← W - taxa × dW
b ← b - taxa × db
```

O produto em D1 é elemento a elemento. Em zero, a implementação escolhe derivada zero para ReLU. `neural.py` implementa essas operações diretamente.

`gradient_check.py` compara cada derivada analítica de uma rede pequena com a diferença central

```text
dL/dθ ≈ [L(θ + ε) - L(θ - ε)] / (2ε)
```

O teste usa ε = 10⁻⁵ e exige erro absoluto máximo menor que 10⁻⁶. Os testes automatizados também verificam a normalização das probabilidades, a redução da perda após um passo de SGD, a leitura IDX e os registros.

## Arquivos

- `neural.py` contém a passagem direta, o backpropagation e o SGD.
- `mnist.py` lê os arquivos IDX e baixa o conjunto.
- `train.py` executa o treino e a avaliação.
- `recording.py` prepara os quadros para o painel.
- `web/` contém a interface estática e os dados gravados.

## Decisões de implementação

- **NumPy** fornece operações matriciais. As derivadas, a propagação dos gradientes e a atualização SGD estão implementadas em Python.
- **Inicialização de He** escala os pesos pela raiz de 2 sobre o número de entradas.
- **Reprodutibilidade** usa semente 42 no treinamento e separação fixa de validação.
- **Visualização estática** usa HTML, CSS, JavaScript e Canvas. Os quadros são exportados pelo treino e podem ser servidos por qualquer hospedagem estática.
- **Avaliação** usa 1.000 exemplos de validação e 10.000 exemplos de teste separados dos 59.000 de treino.

## Hospedagem estática

Publique os arquivos de `web/` na raiz do serviço escolhido. A página não exige servidor Python. O arquivo `data.js` contém os registros do treino e deve acompanhar os demais arquivos.
