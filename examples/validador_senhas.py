"""Modulo de exemplo 2: Utilitarios DevSecOps para validacao de senhas e mascaramento."""

from __future__ import annotations

import re


def validar_forca_senha(senha: str) -> bool:
    """Valida se uma senha atende criterios minimos de seguranca.

    Regras:
    - Minimo de 8 caracteres.
    - Pelo menos 1 letra maiuscula, 1 minuscula, 1 digito e 1 caractere especial.
    """
    if not isinstance(senha, str):
        raise TypeError("A senha deve ser uma string.")
    if len(senha) < 8:
        return False

    has_upper = bool(re.search(r"[A-Z]", senha))
    has_lower = bool(re.search(r"[a-z]", senha))
    has_digit = bool(re.search(r"\d", senha))
    has_special = bool(re.search(r"[^A-Za-z0-9]", senha))
    return has_upper and has_lower and has_digit and has_special


def mascarar_segredo(segredo: str, visiveis_fim: int = 4) -> str:
    """Mascara uma chave/token mantendo visiveis apenas os ultimos `visiveis_fim` caracteres."""
    if not isinstance(segredo, str):
        raise TypeError("O segredo deve ser uma string.")
    if not segredo:
        raise ValueError("O segredo nao pode ser vazio.")
    if visiveis_fim < 0:
        raise ValueError("O numero de caracteres visiveis nao pode ser negativo.")

    if visiveis_fim == 0 or len(segredo) <= visiveis_fim:
        return "*" * len(segredo)
    return "*" * (len(segredo) - visiveis_fim) + segredo[-visiveis_fim:]
