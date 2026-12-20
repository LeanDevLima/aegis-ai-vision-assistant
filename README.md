# 🛡️ Aegis AI — Assistente Inteligente de Monitoramento e Catalogação Pessoal

Monorepo modular em Python com **custo zero** (100% open-source, execução local ou Google Colab) que unifica os **7 desafios práticos de Visão Computacional, Deep Learning e Processamento de Linguagem Natural (PLN)** da **DIO (Digital Innovation One)** em um único assistente inteligente.

---

## 🎯 Visão Geral e Arquitetura

O **Aegis AI** combina um assistente virtual controlado por voz (ou texto no terminal, ideal para WSL2) a um conjunto de módulos independentes de Visão Computacional e avaliação de modelos de Machine Learning:

```mermaid
flowchart TD
    User["Usuário (Voz / Terminal)"] --> CLI["main.py (Orquestrador CLI)"]
    CLI --> Voice["Módulo 7: Voice Assistant (STT + TTS + Comandos Web)"]
    Voice --> Web["Automações Gratuitas (Wikipedia, YouTube, Google Maps)"]
    Voice --> Vision["Gatilhos de Visão Computacional & ML"]
    CLI --> Vision

    Vision --> M1["Módulo 1: Preprocessing (Cinza + Binária)"]
    Vision --> M2["Módulo 2: Transfer Learning (MobileNetV2)"]
    Vision --> M3["Módulo 3: Evaluation Metrics (VP/VN/FP/FN)"]
    Vision --> M4["Módulo 4: Object Detection (YOLO + LabelMe)"]
    Vision --> M5["Módulo 5: Face Recognition (OpenCV + TensorFlow)"]
    Vision --> M6["Módulo 6: Visual Recommender (CNN Embeddings + k-NN)"]

    M2 -.-> M3
```

### Princípios do Projeto
- **Custo Zero Obrigatório:** zero chaves de API pagas (sem OpenAI, sem Google Cloud Vision/Speech pago, sem Google Maps API Key).
- **Detecção Automática de GPU (CUDA) com Fallback para CPU:** otimizado para GPUs locais como **NVIDIA RTX 5060 (8 GB VRAM)** (com `memory_growth` no TensorFlow e detecção automática `cuda:0` no PyTorch/YOLO), com fallback gracioso para CPU caso CUDA não esteja disponível.
- **Compatível com Windows e WSL2 (Ubuntu Linux):** caminhos portáveis via `pathlib.Path` e fallback automático do microfone para entrada de texto no terminal.
- **Execução Modular e Independente:** cada desafio da DIO pode ser executado isoladamente ou integrado via `main.py`.

---

## 📚 Índice Direto dos 7 Desafios da DIO (Módulos Core)

| # | Desafio DIO | Módulo / Pasta | Arquivos Principais | Execução Rápida |
| :-: | :--- | :--- | :--- | :--- |
| **1** | Redução de Dimensionalidade em Imagens (Níveis de Cinza e Binarização — Lena) | [`modules/preprocessing/`](modules/preprocessing/README.md) | `image_converter.py` | `python main.py preprocess --demo` |
| **2** | Treinamento de Redes Neurais com Transfer Learning (Python + Colab) | [`modules/classifier_tl/`](modules/classifier_tl/README.md) | `train_transfer_learning.py`, `transfer_learning_colab.ipynb` | `python main.py train-tl --dataset cats_vs_dogs` |
| **3** | Cálculo de Métricas de Avaliação de Aprendizado | [`modules/metrics/`](modules/metrics/README.md) | `evaluation_metrics.py` | `python main.py metrics --vp 85 --vn 90 --fp 10 --fn 15` |
| **4** | Criação de Base de Dados Rotulada (LabelMe) e Rede YOLO | [`modules/object_detection/`](modules/object_detection/README.md) | `yolo_detector.py`, `prepare_labelme_to_yolo.py`, `data.yaml.example` | `python main.py detect --image data/sample_images/cena.jpg` |
| **5** | Sistema de Detecção e Reconhecimento Facial do Zero (TensorFlow) | [`modules/face_recognition/`](modules/face_recognition/README.md) | `face_system.py`, `train_face_classifier.py` | `python main.py recognize-faces --image data/sample_images/grupo.jpg` |
| **6** | Sistema de Recomendação por Imagens (100% Visual) | [`modules/visual_recommender/`](modules/visual_recommender/README.md) | `recommender.py` | `python main.py recommend --catalog-dir data/datasets/catalog --query data/sample_images/consulta.jpg` |
| **7** | Assistente Virtual com PLN (Speech-to-Text + Text-to-Speech) | [`modules/voice_assistant/`](modules/voice_assistant/README.md) | `tts_module.py`, `stt_module.py`, `commands.py` | `python main.py assistant --text` |

---

## 🚀 Bootcamp: BairesDev - Machine Learning Training (DIO)

Esta seção integra dois desafios práticos de **DevSecOps e Engenharia de IA Generativa com Azure OpenAI** em `src/`, mantendo a arquitetura desacoplada dos módulos de visão computacional clássica:

> **Nota de organização:** Os desafios teóricos/métricas (matriz de confusão, redes neurais e aplicações de Deep Learning) pertencem ao bootcamp **Introdução ao Machine Learning com a BairesDev** e permanecem separados, sem se misturar aos módulos abaixo (`src/stride_api/` e `src/pytest_agent/`).

| # | Desafio Integrado | Pasta / Documentação | Stack Principal | Saída / Exemplos |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **STRIDE Threat Modeling API** — Análise automatizada de ameaças a partir de imagem de diagrama de arquitetura | [`src/stride_api/`](src/stride_api/README.md) | FastAPI + Pydantic + Azure OpenAI (Multimodal) | [`docs/stride/architecture_example.md`](docs/stride/architecture_example.md), [`sample_stride_output.json`](docs/stride/sample_stride_output.json), [`sample_stride_report.md`](docs/stride/sample_stride_report.md) |
| **2** | **Agente Gerador de Testes com Pytest** — Gera `test_<nome>.py` puro com `import pytest` na linha 1 | [`src/pytest_agent/`](src/pytest_agent/README.md) | LangChain (LCEL) + Azure OpenAI + Pytest | [`examples/calculadora.py`](examples/calculadora.py) → [`examples/test_calculadora.py`](examples/test_calculadora.py), [`examples/validador_senhas.py`](examples/validador_senhas.py) → [`examples/test_validador_senhas.py`](examples/test_validador_senhas.py) |

### Passo a Passo — Instalação, `.env`, API STRIDE, Agente Pytest e `pytest`

1. **Instalar dependências** (no ambiente virtual ativado):
   ```bash
   pip install -r requirements.txt
   ```
2. **Configurar credenciais do Azure OpenAI no `.env`** (copie `.env.example` para `.env`, sem versionar segredos):
   ```env
   AZURE_OPENAI_ENDPOINT=https://seu-recurso.openai.azure.com/
   AZURE_OPENAI_API_KEY=sua-chave-azure-openai-aqui
   AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
   AZURE_OPENAI_API_VERSION=2024-06-01
   ```
3. **Executar a API STRIDE (Desafio 1):**
   ```bash
   uvicorn src.stride_api.app:app --reload --port 8000
   ```
   - Swagger UI: `http://localhost:8000/docs`
   - Health check: `GET http://localhost:8000/health`
   - Análise STRIDE via `curl` (aceita `png`, `jpg`, `jpeg`, `webp`):
     ```bash
     curl -X POST "http://localhost:8000/api/v1/analyze-stride" \
       -F "diagram=@caminho/para/diagrama.png" \
       -F "context=Aplicação web em nuvem sujeita à LGPD"
     ```
4. **Executar o Agente Gerador de Testes com LangChain (Desafio 2):**
   ```bash
   python -m src.pytest_agent.agent examples/calculadora.py
   python -m src.pytest_agent.agent examples/validador_senhas.py --output-dir examples
   ```
5. **Executar os testes automatizados com `pytest`:**
   ```bash
   pytest examples/ tests/ -v
   ```

---

## 🗂️ Estrutura do Repositório

```text
aegis-ai-vision-assistant/
├── README.md                          # Documentação principal unificada + índice DIO
├── requirements.txt                   # Dependências Python open-source
├── .env.example                       # Exemplo de variáveis de ambiente (sem segredos)
├── .gitignore                         # Ignora venv, pesos pesados, datasets locais e caches
├── main.py                            # CLI / Orquestrador principal do Aegis AI
├── data/
│   ├── sample_images/                 # Imagens de teste (ex.: lena.png, cenas, consultas)
│   └── datasets/                      # Datasets locais (transfer learning, YOLO, faces, catálogo)
├── outputs/                           # Imagens processadas, gráficos, relatórios JSON e modelos
├── images/                            # Capturas de tela para documentação no GitHub
├── docs/
│   └── stride/                        # Diagrama de referência e exemplos JSON/Markdown da API STRIDE
├── examples/                          # Módulos Python de exemplo + testes pytest gerados
├── src/
│   ├── stride_api/                    # BairesDev ML Training (Desafio 1): API FastAPI STRIDE + Azure OpenAI
│   └── pytest_agent/                  # BairesDev ML Training (Desafio 2): Agente LangChain gerador de pytest
├── tests/                             # Suíte automatizada de testes do repositório
└── modules/
    ├── __init__.py                    # Utilitários compartilhados (paths, logging, GPU/CPU)
    ├── preprocessing/                 # Desafio 1
    ├── classifier_tl/                 # Desafio 2
    ├── metrics/                       # Desafio 3
    ├── object_detection/              # Desafio 4
    ├── face_recognition/              # Desafio 5
    ├── visual_recommender/            # Desafio 6
    └── voice_assistant/               # Desafio 7
```

---

## ⚙️ Instalação Passo a Passo (Windows e WSL2 / Ubuntu)

> **Recomendação de versão do Python:** utilize **Python 3.10 ou 3.11** para máxima compatibilidade entre TensorFlow, PyTorch/Ultralytics e OpenCV.

### 1. Clonar o repositório e configurar variáveis de ambiente

```bash
git clone <url-do-seu-repositorio>
cd aegis-ai-vision-assistant
cp .env.example .env
```

### 2. Criar e ativar o ambiente virtual

**No WSL2 / Ubuntu Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**No Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Suporte Opcional a Áudio/Microfone (Desafio 7)

- **Windows:**
  ```powershell
  pip install pyaudio
  ```
- **WSL2 / Ubuntu Linux:**
  ```bash
  sudo apt update && sudo apt install -y portaudio19-dev espeak-ng
  pip install pyaudio
  ```
  > Caso esteja no WSL2 **sem microfone configurado**, não é obrigatório instalar o PyAudio: o Aegis AI faz fallback automático para entrada via terminal (`python main.py assistant --text`).

### 4. Aceleração GPU NVIDIA RTX 5060 (8 GB VRAM)

- **PyTorch / Ultralytics YOLO (Arquitetura Blackwell / sm_120):** para usar CUDA na série RTX 50, instale o PyTorch com CUDA 12.8+:
  ```bash
  pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
- **TensorFlow:** no WSL2/Ubuntu com drivers NVIDIA atualizados, instale `tensorflow[and-cuda]` ou utilize o notebook `modules/classifier_tl/transfer_learning_colab.ipynb` gratuitamente no Google Colab (GPU T4).
- Caso nenhuma GPU compatível seja detectada, todos os módulos alternam automaticamente para **CPU**.

---

## 🚀 Como Executar

Liste todos os subcomandos disponíveis:
```bash
python main.py --help
```

### Exemplos Práticos

```bash
# Desafio 1: Converter imagem (ou gerar demonstração sintética) em cinza e binária
python main.py preprocess --input data/sample_images/lena.png --threshold 127
python main.py preprocess --demo --threshold 127

# Desafio 2: Transfer Learning (MobileNetV2) com Cats vs Dogs ou dataset próprio
python main.py train-tl --dataset cats_vs_dogs --epochs 5 --fine-tune

# Desafio 3: Calcular Sensibilidade, Especificidade, Acurácia, Precisão e F-score
python main.py metrics --vp 85 --vn 90 --fp 10 --fn 15 --save
python main.py metrics --matrix "[[90, 10], [15, 85]]"

# Desafio 4: Converter anotações do LabelMe para YOLO e detectar objetos
python main.py labelme-to-yolo --labelme-dir data/datasets/labelme_raw --output-dir data/datasets/yolo_custom
python main.py detect --image data/sample_images/cena.jpg
python main.py detect --webcam

# Desafio 5: Treinar classificador facial e reconhecer múltiplas faces (caixas azuis)
python main.py train-faces --dataset-dir data/datasets/faces --crop-faces --epochs 15
python main.py recognize-faces --image data/sample_images/grupo.jpg

# Desafio 6: Recomendação 100% visual por similaridade de cosseno
python main.py recommend --catalog-dir data/datasets/catalog --query data/sample_images/consulta.jpg --top-k 5

# Desafio 7: Assistente virtual (voz ou modo texto no terminal)
python main.py assistant
python main.py assistant --text
```

---

## 🖼️ Evidências e Capturas de Tela (`images/`)

A pasta `images/` está reservada para armazenar capturas de tela dos resultados (painel da Lena binarizada, curvas do Transfer Learning, detecções YOLO, reconhecimento multiface com caixas azuis, grade de recomendação visual e terminal do assistente) para enriquecer a apresentação do portfólio no GitHub.

---

## 🏅 Certificação

Este projeto consolida as entregas práticas do bootcamp **BairesDev - Machine Learning Practitioner** promovido pela **DIO (Digital Innovation One)**:

- **Programa:** BairesDev - Machine Learning Practitioner
- **Carga Horária:** 96 horas
- **Conclusão:** 19 de Dezembro de 2026
- **Código de Autenticação:** `DFNT5OZR`
- **Certificado (PDF):** [Visualizar Certificado (`DFNT5OZR.pdf`)](DFNT5OZR.pdf)

---

## 📄 Licença

Projeto educacional desenvolvido para fins de portfólio e conclusão dos desafios práticos da **DIO**, utilizando exclusivamente bibliotecas open-source.
