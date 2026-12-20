import pytest
from examples.calculadora import (
    calcular_percentual,
    dividir,
    multiplicar,
    somar,
    subtrair,
)


def test_somar_numeros_positivos_e_negativos() -> None:
    assert somar(10, 5) == 15.0
    assert somar(-3, 7) == 4.0
    assert somar(0.1, 0.2) == pytest.approx(0.3)


def test_somar_tipo_invalido_lanca_type_error() -> None:
    with pytest.raises(TypeError):
        somar("10", 5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        somar(True, 2)


def test_subtrair_valores_validos() -> None:
    assert subtrair(20, 8) == 12.0
    assert subtrair(5, 10) == -5.0
    assert subtrair(2.5, 0.5) == pytest.approx(2.0)


def test_subtrair_tipo_invalido_lanca_type_error() -> None:
    with pytest.raises(TypeError):
        subtrair(None, 1)  # type: ignore[arg-type]


def test_multiplicar_valores_e_zero() -> None:
    assert multiplicar(4, 3) == 12.0
    assert multiplicar(-2, 5) == -10.0
    assert multiplicar(99, 0) == 0.0


def test_dividir_valores_validos() -> None:
    assert dividir(10, 2) == 5.0
    assert dividir(7, 2) == pytest.approx(3.5)
    assert dividir(-9, 3) == -3.0


def test_dividir_por_zero_lanca_zero_division_error() -> None:
    with pytest.raises(ZeroDivisionError, match="Divisao por zero"):
        dividir(10, 0)
    with pytest.raises(ZeroDivisionError):
        dividir(10, 0.0)


def test_dividir_tipo_invalido_lanca_type_error() -> None:
    with pytest.raises(TypeError):
        dividir(10, "2")  # type: ignore[arg-type]


def test_calcular_percentual_sucesso_e_erro() -> None:
    assert calcular_percentual(150, 20) == pytest.approx(30.0)
    assert calcular_percentual(200, 0) == 0.0
    with pytest.raises(TypeError):
        calcular_percentual("200", 10)  # type: ignore[arg-type]
