from dataclasses import dataclass

import pandas as pd

from app import config
from app.models.artefatos import carregar_avaliacao, carregar_simulador
from app.controllers.formato import num, pct
from app.models.conteudo import ler_conteudo
from app.models.features import ELO_INICIAL, FEATURES, REGRESSAO_TEMPORADA, VANTAGEM_MANDO
from app.models.preditor import CLASSES, PRIMEIRA_TEMPORADA_TREINO, TEMPORADA_TESTE


@dataclass
class Previsao:
    p_mandante: float
    p_empate: float
    p_visitante: float
    elo_mandante: float
    elo_visitante: float
    forma_mandante: float
    forma_visitante: float
    texto_porque: str


@dataclass
class DadosSimulador:
    times: list[str]
    indice_mandante: int
    indice_visitante: int
    texto_modelo: str
    texto_recomendacao: str


def _indice(times: list[str], time: str, padrao: int) -> int:
    return times.index(time) if time in times else padrao


def dados_da_pagina() -> DadosSimulador:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    times = times_disponiveis()
    av = carregar_avaliacao(config.ARTEFATOS)
    metricas = av["metricas"].set_index("modelo").acuracia
    return DadosSimulador(
        times=times,
        indice_mandante=_indice(times, "Palmeiras", 0),
        indice_visitante=_indice(times, "Flamengo", 1),
        texto_modelo=ler_conteudo(
            "simulador_modelo",
            primeira=PRIMEIRA_TEMPORADA_TREINO,
            ultima=TEMPORADA_TESTE,
            regressao=pct(REGRESSAO_TEMPORADA, 0),
            elo_inicial=num(ELO_INICIAL, 0),
        ),
        texto_recomendacao=ler_conteudo(
            "simulador_recomendacao",
            limiar=pct(av["limiar"], 0),
            fracao=pct(av["fracao_confiante"]),
            pct_conf=pct(av["pct_mandante_vence_confiante"]),
            pct_resto=pct(av["pct_mandante_vence_resto"]),
            acuracia_logistica=pct(metricas["Regressão logística"]),
            acuracia_referencia=pct(metricas["Sempre o mandante"]),
            concordam=av["total_jogos"] - av["jogos_discordantes"],
            total=av["total_jogos"],
            discordantes=av["jogos_discordantes"],
            acertos_modelo=av["acertos_modelo_discordantes"],
            acertos_mandante=av["acertos_mandante_discordantes"],
        ),
    )


def times_disponiveis() -> list[str]:
    return carregar_simulador(config.ARTEFATOS)[2]


def prever_confronto(mandante: str, visitante: str) -> Previsao:
    if mandante == visitante:
        raise ValueError("Escolha dois times diferentes.")
    modelo, estado, times = carregar_simulador(config.ARTEFATOS)
    for time in (mandante, visitante):
        if time not in times:
            raise ValueError(f"Time indisponível para previsão: {time}.")
    feats = estado.features_confronto(mandante, visitante)
    proba = modelo.predict_proba(pd.DataFrame([{f: feats[f] for f in FEATURES}]))[0]
    por_classe = dict(zip(modelo.classes_, proba))
    # CLASSES = ["E", "M", "V"]; mapeia pelo rótulo, não pela posição
    if sorted(CLASSES) != sorted(por_classe):
        raise RuntimeError(f"Classes do modelo inesperadas: {sorted(por_classe)}.")
    return Previsao(
        p_mandante=float(por_classe["M"]),
        p_empate=float(por_classe["E"]),
        p_visitante=float(por_classe["V"]),
        elo_mandante=feats["elo_mandante"],
        elo_visitante=feats["elo_visitante"],
        forma_mandante=feats["forma_mandante"],
        forma_visitante=feats["forma_visitante"],
        texto_porque=ler_conteudo(
            "simulador_porque",
            mandante=mandante,
            visitante=visitante,
            elo_mandante=num(feats["elo_mandante"], 0),
            elo_visitante=num(feats["elo_visitante"], 0),
            forma_mandante=num(feats["forma_mandante"], 2),
            forma_visitante=num(feats["forma_visitante"], 2),
            vantagem_mando=num(VANTAGEM_MANDO, 0),
        ),
    )
