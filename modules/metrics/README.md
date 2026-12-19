# Desafio 3 (DIO) — Cálculo de Métricas de Avaliação de Aprendizado

Implementação em **Python puro** (sem dependências obrigatórias externas) para cálculo das principais métricas de avaliação de modelos de classificação a partir de `VP`, `VN`, `FP` e `FN` ou de uma matriz de confusão arbitrária.

## Fórmulas Implementadas

| Métrica | Fórmula |
| :--- | :--- |
| **Sensibilidade (Recall)** | $\text{VP} / (\text{VP} + \text{FN})$ |
| **Especificidade** | $\text{VN} / (\text{FP} + \text{VN})$ |
| **Acurácia** | $(\text{VP} + \text{VN}) / N$, onde $N = \text{VP} + \text{VN} + \text{FP} + \text{FN}$ |
| **Precisão** | $\text{VP} / (\text{VP} + \text{FP})$ |
| **F-score (F1)** | $2 \cdot (\text{Precisão} \cdot \text{Sensibilidade}) / (\text{Precisão} + \text{Sensibilidade})$ |

Todas as divisões possuem tratamento seguro contra divisão por zero (retornando `0.0` com aviso no log).

## Como Executar

```bash
# Exemplo padrão (VP=85, VN=90, FP=10, FN=15)
python -m modules.metrics.evaluation_metrics

# Valores personalizados + exportação de relatório JSON e gráfico em outputs/metrics/
python -m modules.metrics.evaluation_metrics --vp 120 --vn 80 --fp 12 --fn 8 --save

# A partir de uma matriz de confusão arbitrária [[VN, FP], [FN, VP]]
python main.py metrics --matrix "[[90, 10], [15, 85]]"
```
