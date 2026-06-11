# 🐱🐶 Transfer Learning — Cats vs. Dogs

> Projeto desenvolvido como entrega do desafio de Deep Learning da [DIO](https://www.dio.me/), aplicando Transfer Learning com MobileNetV2 para classificação binária de imagens de gatos e cachorros.

---

## 📋 Sobre o Projeto

Este projeto implementa **Transfer Learning** utilizando a rede **MobileNetV2** pré-treinada no ImageNet para classificar imagens em duas classes: **gatos** e **cachorros**.

O dataset é carregado automaticamente via **TensorFlow Datasets** (`cats_vs_dogs`), sem necessidade de download manual — tudo acontece na nuvem ou localmente via cache.

---

## 🧠 O que é Transfer Learning?

Transfer Learning é a técnica de **reaproveitar pesos de uma rede já treinada** em um grande dataset (como o ImageNet com 1,2 milhão de imagens) e adaptá-la para uma nova tarefa com menos dados e menos tempo de treinamento.

Em vez de aprender do zero como detectar bordas, texturas e formas, aproveitamos tudo que o modelo já aprendeu — e apenas ensinamos a ele a distinguir gatos de cachorros.

```
Conhecimento prévio (ImageNet)
         ↓
  MobileNetV2 Base
         ↓
  Nova camada de classificação
         ↓
  Gato ou Cachorro?
```

---

## 🏗️ Arquitetura do Modelo

```
Input (224×224×3)
       ↓
MobileNetV2 (base — pesos ImageNet, congelada na Fase 1)
       ↓
GlobalAveragePooling2D
       ↓
Dense(128, relu)
       ↓
Dropout(0.3)
       ↓
Dense(1, sigmoid) → probabilidade [0, 1]
```

### Estratégia em 2 Fases

| Fase | Base MobileNetV2 | Camadas novas | Learning Rate | Objetivo |
|------|-----------------|---------------|---------------|----------|
| **1 — Feature Extraction** | ❄️ Congelada | 🔥 Treinando | `1e-3` | Treinar só o classificador |
| **2 — Fine-Tuning** | 🔓 Últimas 30 camadas | 🔥 Treinando | `1e-5` | Refinar pesos para o domínio |

---

## 📦 Dataset

| Atributo | Detalhe |
|----------|---------|
| **Nome** | `oxford_iiit_pet` |
| **Fonte** | TensorFlow Datasets (Oxford-IIIT Pet Dataset) |
| **Total de imagens** | ~7.400 |
| **Classes originais** | 37 raças (12 de gato, 25 de cachorro) |
| **Classes binarizadas** | `cat` (0), `dog` (1) |
| **Split utilizado** | 80% treino / 10% validação / 10% teste |
| **Tamanho redimensionado** | 224×224 pixels |
| **Download** | Automático via `tfds.load()` (~800 MB) |

> ✅ **Sem necessidade de download manual.** O TensorFlow Datasets baixa, extrai e cacheia automaticamente.
>
> ℹ️ **Por que `oxford_iiit_pet` e não `cats_vs_dogs`?** O zip original do dataset `cats_vs_dogs` (Microsoft) contém arquivos corrompidos (`PetImages/Cat/0.jpg`) que causam `KeyError` ao extrair localmente. O `oxford_iiit_pet` é equivalente para o objetivo do projeto e não possui esse problema. As labels de 37 raças são binarizadas no código: raças 0–11 = gato, 12–36 = cachorro.

---

## 🔧 Pré-processamento e Augmentation

- **Redimensionamento:** todas as imagens para `224×224`
- **Normalização:** pixels escalados para `[-1, 1]` (padrão MobileNetV2)
- **Augmentation (apenas treino):**
  - Flip horizontal aleatório
  - Variação de brilho (`±10%`)
  - Variação de contraste (`±10%`)

---

## 🚀 Como Executar

### Pré-requisitos

```bash
pip install tensorflow tensorflow-datasets matplotlib numpy
```

> **Python recomendado:** 3.9+  
> **TensorFlow:** 2.12+

### Executando no VS Code

1. Clone o repositório:
```bash
git clone https://github.com/SEU_USUARIO/transfer-learning-cats-dogs.git
cd transfer-learning-cats-dogs
```

2. Instale as dependências:
```bash
pip install tensorflow tensorflow-datasets matplotlib numpy
```

3. Abra o arquivo `transfer_learning_cats_dogs.ipynb` no VS Code com a extensão **Jupyter**

4. Execute célula por célula (`Shift + Enter`)

> 💡 Na primeira execução, o dataset (~800 MB) será baixado automaticamente. Nas execuções seguintes, usa o cache local.

### Executando no Google Colab (alternativo)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

Faça upload do `.ipynb` no Colab — não é necessária nenhuma alteração no código.

---

## 📁 Estrutura do Repositório

```
transfer-learning-cats-dogs/
│
├── transfer_learning_cats_dogs.ipynb   # Notebook principal
├── README.md                           # Este arquivo
│
└── images/                             # Capturas geradas pelo notebook
    ├── exemplos_dataset.png            # Amostras do dataset
    ├── curva_accuracy.png              # Curva de acurácia (Fase 1 + Fase 2)
    ├── curva_loss.png                  # Curva de loss
    └── predicoes.png                   # Predições visuais no conjunto de teste
```

> O arquivo `modelo_cats_vs_dogs.keras` é gerado localmente ao executar o notebook (não versionado por tamanho).

---

## 📊 Resultados Esperados

| Métrica | Fase 1 (Feature Extraction) | Fase 2 (Fine-Tuning) |
|---------|----------------------------|----------------------|
| Val Accuracy | ~96% | ~97–98% |
| Test Accuracy | — | ~97% |

> Os valores exatos variam conforme hardware e inicialização aleatória.

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Uso |
|-----------|-----|
| Python 3.10 | Linguagem principal |
| TensorFlow / Keras | Framework de deep learning |
| TensorFlow Datasets | Carregamento automático do dataset |
| MobileNetV2 | Rede base pré-treinada (Transfer Learning) |
| Matplotlib | Visualizações e curvas de aprendizado |
| NumPy | Manipulação de arrays |
| VS Code + Jupyter | Ambiente de desenvolvimento |

---

## 📚 Conceitos Aplicados

- ✅ **Transfer Learning** com modelo pré-treinado no ImageNet
- ✅ **Feature Extraction** — classificador treinado sobre base congelada
- ✅ **Fine-Tuning** — descongelamento parcial com learning rate reduzido
- ✅ **Data Augmentation** — para reduzir overfitting
- ✅ **Pipeline tf.data** — com prefetch e paralelismo para eficiência
- ✅ **Early Stopping** — evita overfitting automaticamente
- ✅ **Classificação binária** com sigmoid + binary_crossentropy

---

## 🔗 Referências

- [TensorFlow Datasets — cats_vs_dogs](https://www.tensorflow.org/datasets/catalog/cats_vs_dogs)
- [MobileNetV2 — Keras Applications](https://keras.io/api/applications/mobilenet/)
- [Transfer Learning Guide — TensorFlow](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Microsoft Dataset — Kaggle](https://www.microsoft.com/en-us/download/details.aspx?id=54765)
- [Notebook de referência — ml4a](https://colab.research.google.com/github/kylemath/ml4a-guides/blob/master/notebooks/transfer-learning.ipynb)

---

## 👩‍💻 Autora

Desenvolvido como parte do bootcamp de IA/ML da **DIO (Digital Innovation One)**.

---

*Feito com 🧠 TensorFlow e ☕ muito café*
