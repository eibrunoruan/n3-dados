from dataclasses import dataclass

import pandas as pd

from app import config
from app.models.artefatos import carregar_avaliacao
from app.models.conteudo import ler_conteudo

_NOMES_CLASSES = {"E": "Empate", "M": "Mandante", "V": "Visitante"}


@dataclass
class DadosAvaliacao:
    metricas: pd.DataFrame
    texto_comparacao: str
    rotulo_confianca: str
    valor_confianca: str
    ajuda_confianca: str
    texto_confianca: str
    matriz: list[list[int]]
    coeficientes: pd.DataFrame
    variavel_mais_forte: str
    texto_coeficientes: str
    texto_limitacoes: str


def variavel_mais_forte(coeficientes: pd.DataFrame) -> tuple[str, str, float]:
    """Variável, classe e valor do coeficiente de maior valor absoluto."""
    empilhado = coeficientes.stack()
    variavel, classe = empilhado.abs().idxmax()
    return variavel, classe, float(empilhado[(variavel, classe)])


def _coeficientes_para_grafico(coeficientes: pd.DataFrame) -> pd.DataFrame:
    return (
        coeficientes.rename(columns=_NOMES_CLASSES)
        .reset_index(names="variável")
        .melt(id_vars="variável", var_name="classe", value_name="coeficiente")
    )


def dados_da_pagina() -> DadosAvaliacao:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    av = carregar_avaliacao(config.ARTEFATOS)
    metricas = av["metricas"].set_index("modelo")
    logistica = metricas.loc["Regressão logística"]
    referencia = metricas.loc["Sempre o mandante"]
    variavel, classe, valor = variavel_mais_forte(av["coeficientes"])
    return DadosAvaliacao(
        metricas=av["metricas"].rename(
            columns={"modelo": "Modelo", "acuracia": "Acurácia", "log_loss": "Log-loss (menor é melhor)"}
        ),
        texto_comparacao=ler_conteudo(
            "avaliacao_comparacao",
            acuracia_logistica=logistica.acuracia,
            acuracia_referencia=referencia.acuracia,
            log_loss_logistica=logistica.log_loss,
            log_loss_referencia=referencia.log_loss,
        ),
        rotulo_confianca=f"Acurácia quando a maior probabilidade é ≥ {av['limiar']:.0%}",
        valor_confianca=f"{av['acuracia_confiante']:.1%}",
        ajuda_confianca=f"Vale para {av['fracao_confiante']:.1%} dos jogos de 2024.",
        texto_confianca=ler_conteudo(
            "avaliacao_confianca",
            fracao_confiante=av["fracao_confiante"],
            limiar=av["limiar"],
            acuracia_confiante=av["acuracia_confiante"],
            acuracia_logistica=logistica.acuracia,
        ),
        matriz=av["matrizes"]["Regressão logística"],
        coeficientes=_coeficientes_para_grafico(av["coeficientes"]),
        variavel_mais_forte=variavel,
        texto_coeficientes=ler_conteudo(
            "avaliacao_coeficientes", variavel=variavel, coeficiente=valor, classe=_NOMES_CLASSES[classe]
        ),
        texto_limitacoes=ler_conteudo("avaliacao_limitacoes"),
    )
