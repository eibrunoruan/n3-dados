from app import config


def ler_conteudo(nome: str, **valores) -> str:
    """Lê app/conteudo/<nome>.md; com valores, preenche os placeholders {chave}."""
    texto = (config.RAIZ / "app" / "conteudo" / f"{nome}.md").read_text(encoding="utf-8").strip()
    return texto.format(**valores) if valores else texto
