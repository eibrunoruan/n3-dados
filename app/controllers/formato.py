"""Formatação pt-BR dos números e frases curtas calculadas que entram nos textos das páginas."""


def num(valor: float, casas: int = 1, sinal: bool = False) -> str:
    texto = f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"
    return texto.replace(".", ",")


def pct(valor: float, casas: int = 1) -> str:
    """Fração (0,487) para percentual pt-BR ("48,7%")."""
    return num(valor * 100, casas) + "%"


def frase_confiantes(confiantes: int, palpite_mandante: int) -> str:
    """Diz se, nos jogos confiantes, o palpite do modelo coincide com a regra "sempre o mandante"."""
    if confiantes == palpite_mandante:
        return (
            f"o palpite foi mandante em todos os {confiantes} jogos, então acerta exatamente o mesmo que a regra do mandante "
            "(não é acerto extra do modelo)"
        )
    return (
        f"o palpite foi mandante em {palpite_mandante} dos {confiantes} jogos, "
        "então só nesses o acerto coincide com o da regra do mandante"
    )
