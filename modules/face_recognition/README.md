# Desafio 5 (DIO) — Sistema de Detecção e Reconhecimento Facial do Zero (TensorFlow + OpenCV)

Sistema de reconhecimento facial construído em **duas etapas** independentes:

1. **Detecção simultânea de múltiplas faces (OpenCV):** utiliza Haar Cascade (`haarcascade_frontalface_default.xml`, com fallback automático) para localizar todos os rostos em uma foto ou frame da webcam.
2. **Classificação de identidades (TensorFlow/Keras):** rede neural convolucional (`cnn` do zero ou `mobilenetv2`) treinada em `train_face_classifier.py` para classificar cada rosto recortado.

Na imagem de saída (`outputs/face_recognition/`), o sistema desenha **bounding boxes azuis** com o rótulo `nome (confiança)` sobre cada rosto detectado.

## Estrutura Esperada do Dataset de Faces

```text
data/datasets/faces/
├── ana/
│   ├── foto1.jpg
│   └── foto2.jpg
└── bruno/
    ├── foto1.jpg
    └── foto2.jpg
```

## Como Executar

```bash
# 1. Treinar o classificador facial em TensorFlow (com recorte automático das faces)
python -m modules.face_recognition.train_face_classifier \
    --dataset-dir data/datasets/faces \
    --architecture cnn \
    --crop-faces \
    --epochs 15

# 2. Reconhecer múltiplas faces em uma imagem (desenha caixas azuis com nome e confiança)
python -m modules.face_recognition.face_system --image data/sample_images/grupo.jpg

# 3. Reconhecimento em tempo real via webcam
python main.py recognize-faces --webcam
```

> **Modo Fallback:** mesmo antes de treinar o classificador (`face_classifier.keras`), o `face_system.py` funciona imediatamente detectando múltiplas faces e marcando-as com caixas azuis.
