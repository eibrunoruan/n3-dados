from dataclasses import dataclass

import pandas as pd

from app import config
from app.controllers.formato import num, pct
from app.models.artefatos import carregar_avaliacao
from app.models.conteudo import ler_conteudo
from app.models.features import ELO_INICIAL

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


def frase_empates(empates: int, total: int) -> str:
    if empates == 0:
        return f"não previu nenhum empate em 2024 (0 de {total})"
    plural = "empate" if empates == 1 else "empates"
    return f"previu só {empates} {plural} em 2024 ({empates} de {total})"


def _forca_relativa(coeficientes: pd.DataFrame, variavel: str) -> tuple[float, float]:
    """Maior |coef| da variável e maior |coef| entre as demais."""
    absolutos = coeficientes.abs()
    return float(absolutos.loc[variavel].max()), float(absolutos.drop(variavel).max().max())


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
    forte, demais = _forca_relativa(av["coeficientes"], variavel)
    freq = av["frequencias_treino"]
    return DadosAvaliacao(
        metricas=av["metricas"].rename(
            columns={"modelo": "Modelo", "acuracia": "Acurácia", "log_loss": "Log-loss (menor é melhor)"}
        ),
        texto_comparacao=ler_conteudo(
            "avaliacao_comparacao",
            acuracia_logistica=pct(logistica.acuracia),
            acuracia_referencia=pct(referencia.acuracia),
            log_loss_logistica=num(logistica.log_loss, 3),
            log_loss_referencia=num(referencia.log_loss, 3),
            freq_m=pct(freq["M"], 0),
            freq_e=pct(freq["E"], 0),
            freq_v=pct(freq["V"], 0),
        ),
        rotulo_confianca=f"Mandante vence quando o modelo dá ≥ {pct(av['limiar'], 0)} a um lado",
        valor_confianca=pct(av["pct_mandante_vence_confiante"]),
        ajuda_confianca=(
            f"Vale para {pct(av['fracao_confiante'])} dos jogos de 2024; "
            f"nos demais, o mandante vence {pct(av['pct_mandante_vence_resto'])}. "
            "Não é acerto do modelo: a regra do mandante acerta o mesmo tanto nesses jogos."
        ),
        texto_confianca=ler_conteudo(
            "avaliacao_confianca",
            concordam=av["total_jogos"] - av["jogos_discordantes"],
            total=av["total_jogos"],
            discordantes=av["jogos_discordantes"],
            acertos_modelo=av["acertos_modelo_discordantes"],
            acertos_mandante=av["acertos_mandante_discordantes"],
            limiar=pct(av["limiar"], 0),
            fracao=pct(av["fracao_confiante"]),
            pct_conf=pct(av["pct_mandante_vence_confiante"]),
            pct_resto=pct(av["pct_mandante_vence_resto"]),
            acuracia_mandante_confiante=pct(av["acuracia_mandante_confiante"]),
            acuracia_confiante=pct(av["acuracia_confiante"]),
        ),
        matriz=av["matrizes"]["Regressão logística"],
        coeficientes=_coeficientes_para_grafico(av["coeficientes"]),
        variavel_mais_forte=variavel,
        texto_coeficientes=ler_conteudo(
            "avaliacao_coeficientes",
            variavel=variavel,
            coeficiente=num(valor, 2, sinal=True),
            classe=_NOMES_CLASSES[classe],
            x=num(forte, 2),
            y=num(demais, 2),
            razao=num(forte / demais, 0),
        ),
        texto_limitacoes=ler_conteudo(
            "avaliacao_limitacoes",
            frase_empates=frase_empates(av["empates_previstos"], av["total_jogos"]),
            elo_inicial=num(ELO_INICIAL, 0),
        ),
    )
