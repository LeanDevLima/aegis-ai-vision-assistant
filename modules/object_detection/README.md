# Desafio 4 (DIO) — Base de Dados Rotulada (LabelMe) e Rede YOLO

Módulo de detecção de objetos baseado no **Ultralytics YOLO**, com suporte a inferência em imagens/webcam, detecção automática de GPU CUDA (com fallback para CPU) e utilitário para converter anotações do **LabelMe** para o formato YOLO.

## Arquivos do Módulo
- `yolo_detector.py`: inferência em imagem ou webcam desenhando *bounding boxes*, rótulo e confiança + comando `--train` para retreinamento.
- `prepare_labelme_to_yolo.py`: converte arquivos `.json` do LabelMe em `.txt` no padrão YOLO (`<class_id> <cx> <cy> <w> <h>`), faz split `train/val` e gera `data.yaml`.
- `data.yaml.example`: modelo de configuração combinando classes base (COCO) + **2 novas classes customizadas** (`cracha_aegis` e `garrafa_termica`).

## Passo a Passo: Treinando com pelo menos 2 Novas Classes Customizadas

1. **Coleta e Rotulagem no LabelMe (gratuito):**
   - Instale o LabelMe localmente (`pip install labelme`) e execute `labelme`.
   - Rotule suas imagens criando retângulos (*Create Rectangle*) para suas **2 (ou mais) novas classes customizadas** (ex.: `cracha_aegis`, `garrafa_termica`) e, opcionalmente, objetos base do COCO presentes na cena (`person`, `laptop`, `cell phone`, `backpack`).
   - Salve as imagens e os respectivos arquivos `.json` em `data/datasets/labelme_raw/`.

2. **Conversão automática LabelMe → YOLO:**
   ```bash
   python -m modules.object_detection.prepare_labelme_to_yolo \
       --labelme-dir data/datasets/labelme_raw \
       --output-dir data/datasets/yolo_custom \
       --classes person laptop "cell phone" backpack cracha_aegis garrafa_termica \
       --val-ratio 0.2
   ```
   O script criará `images/train`, `images/val`, `labels/train`, `labels/val`, `classes.txt` e o `data.yaml` (você também pode copiar e adaptar `data.yaml.example`).

3. **Retreinamento (Transfer Learning a partir dos pesos pré-treinados COCO `yolov8n.pt`):**
   ```bash
   python -m modules.object_detection.yolo_detector \
       --train \
       --model yolov8n.pt \
       --data data/datasets/yolo_custom/data.yaml \
       --epochs 30 \
       --imgsz 640
   ```
   Os novos pesos treinados serão salvos em `outputs/object_detection/runs/aegis_custom_yolo/weights/best.pt`.

## Como Executar Inferência

```bash
# Inferência em imagem com modelo pré-treinado COCO (baixa yolov8n.pt automaticamente)
python -m modules.object_detection.yolo_detector --image data/sample_images/cena.jpg

# Inferência com seu modelo customizado treinado
python -m modules.object_detection.yolo_detector \
    --model outputs/object_detection/runs/aegis_custom_yolo/weights/best.pt \
    --image data/sample_images/cena.jpg

# Inferência em tempo real pela webcam (pressione 'q' para sair)
python main.py detect --webcam
```
