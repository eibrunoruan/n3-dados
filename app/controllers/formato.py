"""Formatação pt-BR dos números que entram nos textos das páginas."""


def num(valor: float, casas: int = 1, sinal: bool = False) -> str:
    texto = f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"
    return texto.replace(".", ",")


def pct(valor: float, casas: int = 1) -> str:
    """Fração (0,487) para percentual pt-BR ("48,7%")."""
    return num(valor * 100, casas) + "%"
