# Desafio 1 (DIO) — Redução de Dimensionalidade: Níveis de Cinza e Binarização

Módulo responsável por converter uma imagem colorida RGB (como a clássica **Lena**) em:

1. **Níveis de Cinza (`0` a `255`)** utilizando a fórmula matemática explícita de luminância ITU-R BT.601 em NumPy:
   $$Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$
2. **Imagem Binarizada / Preto e Branco (`0` e `255`)** a partir de um limiar (*threshold*) configurável:
   $$B(y, x) = \begin{cases} 255 & \text{se } Y(y, x) \ge T \\ 0 & \text{caso contrário} \end{cases}$$

Além dos arquivos individuais, o script gera automaticamente um painel comparativo lado a lado (*Imagem Original*, *Imagem em Cinza*, *Imagem Binária*) com Matplotlib em `outputs/preprocessing/`.

## Como Executar

```bash
# Usando a imagem da Lena colocada em data/sample_images/lena.png
python -m modules.preprocessing.image_converter --input data/sample_images/lena.png --threshold 127

# Modo demonstração (gera imagem sintética colorida em memória se não houver arquivo)
python -m modules.preprocessing.image_converter --demo --threshold 127

# Via CLI principal do Aegis AI
python main.py preprocess --demo --threshold 120
```

## Saídas Geradas (`outputs/preprocessing/`)
- `<nome>_gray.png`: imagem em escala de cinza (8 bits).
- `<nome>_binary_t<T>.png`: imagem binarizada (apenas pixels `0` e `255`).
- `<nome>_comparison_t<T>.png`: gráfico comparativo lado a lado dos 3 estágios.
