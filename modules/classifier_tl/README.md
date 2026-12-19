# Desafio 2 (DIO) — Transfer Learning com TensorFlow/Keras (MobileNetV2)

Pipeline de classificação binária utilizando **Transfer Learning** sobre a rede `MobileNetV2` pré-treinada no ImageNet, disponível tanto como script Python local (`train_transfer_learning.py`) quanto como notebook pronto para **Google Colab** (`transfer_learning_colab.ipynb`).

## Principais Recursos
- **Dataset padrão gratuito:** baixa automaticamente o `cats_and_dogs_filtered` (gatos vs cachorros).
- **Troca fácil de dataset:** basta informar `--dataset-dir` apontando para qualquer pasta com **2 subpastas de classes** (ex.: `organizado/` e `desorganizado/`, ou `com_capacete/` e `sem_capacete/`).
- **Duas fases de treinamento:** extração de características (base congelada) + *Fine-Tuning* opcional (`--fine-tune`).
- **GPU/CPU automático:** configura `memory_growth` na GPU NVIDIA (ex.: RTX 5060) com fallback para CPU.
- **Avaliação integrada:** calcula a matriz de confusão e métricas completas (Desafio 3) ao fim do treino.

## Como Executar Localmente

```bash
# Dataset padrão (Cats vs Dogs)
python -m modules.classifier_tl.train_transfer_learning --dataset cats_vs_dogs --epochs 5 --fine-tune

# Dataset próprio com 2 classes
python -m modules.classifier_tl.train_transfer_learning --dataset-dir data/datasets/meu_dataset --epochs 8

# Via CLI principal
python main.py train-tl --dataset cats_vs_dogs --epochs 5
```

## Como Executar no Google Colab
1. Faça upload do arquivo `transfer_learning_colab.ipynb` em [colab.research.google.com](https://colab.research.google.com/).
2. Em **Ambiente de execução → Alterar tipo de ambiente de execução**, selecione **GPU T4** (gratuito).
3. Execute as células em ordem. Para usar um dataset próprio no Google Drive, altere `USE_CUSTOM_DATASET = True`.
