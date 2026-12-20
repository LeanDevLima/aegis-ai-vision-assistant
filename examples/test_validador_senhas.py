import pytest
from examples.validador_senhas import mascarar_segredo, validar_forca_senha


def test_validar_forca_senha_forte_retorna_true() -> None:
    assert validar_forca_senha("Aegis@2026!") is True
    assert validar_forca_senha("Str0ng#Pass") is True


def test_validar_forca_senha_fraca_retorna_false() -> None:
    assert validar_forca_senha("Ab1!") is False  # menos de 8 caracteres
    assert validar_forca_senha("aegis@2026") is False  # sem maiuscula
    assert validar_forca_senha("AEGIS@2026") is False  # sem minuscula
    assert validar_forca_senha("Aegis@Segura") is False  # sem digito
    assert validar_forca_senha("Aegis2026") is False  # sem caractere especial


def test_validar_forca_senha_tipo_invalido_lanca_type_error() -> None:
    with pytest.raises(TypeError):
        validar_forca_senha(12345678)  # type: ignore[arg-type]


def test_mascarar_segredo_sucesso_e_bordas() -> None:
    assert mascarar_segredo("sk-live-1234567890", visiveis_fim=4) == "**************7890"
    assert mascarar_segredo("abc", visiveis_fim=4) == "***"
    assert mascarar_segredo("segredo", visiveis_fim=0) == "*******"


def test_mascarar_segredo_erros_esperados() -> None:
    with pytest.raises(ValueError, match="vazio"):
        mascarar_segredo("")
    with pytest.raises(ValueError, match="negativo"):
        mascarar_segredo("token1234", visiveis_fim=-1)
    with pytest.raises(TypeError):
        mascarar_segredo(None)  # type: ignore[arg-type]
