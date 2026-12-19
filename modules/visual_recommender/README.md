# Desafio 6 (DIO) — Sistema de Recomendação por Imagens (100% Visual)

Motor de recomendação baseado **exclusivamente em similaridade visual** (formato, cor e textura), sem utilizar nenhum dado textual (preço, marca, modelo, loja ou palavras do nome do arquivo).

## Como Funciona
1. Uma CNN pré-treinada no ImageNet (`MobileNetV2` ou `ResNet50` com `include_top=False, pooling='avg'`) extrai o vetor de *embeddings* visuais de cada imagem do catálogo.
2. Os vetores são normalizados (norma L2) e salvos em cache local (`outputs/visual_recommender/embeddings_<backbone>.npz`) para consultas instantâneas.
3. O algoritmo `NearestNeighbors(metric='cosine')` do `scikit-learn` encontra os `top-k` itens mais próximos da imagem de consulta.
4. O módulo gera uma grade visual comparando a **Imagem Consulta** com os itens recomendados e seus percentuais de similaridade.

## Como Executar

1. Coloque as imagens do seu catálogo (ex.: relógios, tênis, mochilas, camisetas) em `data/datasets/catalog/`.
2. Execute a recomendação:

```bash
# Usando MobileNetV2 (mais rápido)
python -m modules.visual_recommender.recommender \
    --catalog-dir data/datasets/catalog \
    --query data/sample_images/consulta.jpg \
    --top-k 5 \
    --backbone mobilenetv2

# Usando ResNet50 via CLI principal
python main.py recommend --catalog-dir data/datasets/catalog --query data/sample_images/consulta.jpg --backbone resnet50
```

A grade visual será salva automaticamente em `outputs/visual_recommender/<consulta>_recommendations.png`.
