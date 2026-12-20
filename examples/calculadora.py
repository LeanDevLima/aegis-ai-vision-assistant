"""Modulo de exemplo 1: Calculadora aritmetica com validacao de tipos e divisao por zero."""

from __future__ import annotations

Numero = int | float


def _validar_numero(valor: object, nome_parametro: str) -> float:
    """Garante que o argumento seja int ou float (rejeitando bool e strings)."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise TypeError(
            f"O parametro '{nome_parametro}' deve ser numerico (int ou float), recebido: {type(valor).__name__}."
        )
    return float(valor)


def somar(a: Numero, b: Numero) -> float:
    """Retorna a soma de dois numeros `a + b`."""
    return _validar_numero(a, "a") + _validar_numero(b, "b")


def subtrair(a: Numero, b: Numero) -> float:
    """Retorna a diferenca entre dois numeros `a - b`."""
    return _validar_numero(a, "a") - _validar_numero(b, "b")


def multiplicar(a: Numero, b: Numero) -> float:
    """Retorna o produto de dois numeros `a * b`."""
    return _validar_numero(a, "a") * _validar_numero(b, "b")


def dividir(a: Numero, b: Numero) -> float:
    """Retorna o quociente `a / b`, lancando ZeroDivisionError quando `b == 0`."""
    numerador = _validar_numero(a, "a")
    denominador = _validar_numero(b, "b")
    if denominador == 0.0:
        raise ZeroDivisionError("Divisao por zero nao e permitida.")
    return numerador / denominador


def calcular_percentual(valor: Numero, percentual: Numero) -> float:
    """Calcula `percentual`% de `valor` (ex.: 20% de 150 = 30.0)."""
    base = _validar_numero(valor, "valor")
    taxa = _validar_numero(percentual, "percentual")
    return (base * taxa) / 100.0
