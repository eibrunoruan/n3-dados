from dataclasses import dataclass

import pandas as pd

from app import config
from app.models.artefatos import carregar_avaliacao, carregar_simulador
from app.models.conteudo import ler_conteudo
from app.models.features import FEATURES
from app.models.preditor import CLASSES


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
    texto_recomendacao: str


def _indice(times: list[str], time: str, padrao: int) -> int:
    return times.index(time) if time in times else padrao


def dados_da_pagina() -> DadosSimulador:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    times = times_disponiveis()
    av = carregar_avaliacao(config.ARTEFATOS)
    referencia = av["metricas"].set_index("modelo").loc["Sempre o mandante", "acuracia"]
    return DadosSimulador(
        times=times,
        indice_mandante=_indice(times, "Palmeiras", 0),
        indice_visitante=_indice(times, "Flamengo", 1),
        texto_recomendacao=ler_conteudo(
            "simulador_recomendacao",
            limiar=av["limiar"],
            acuracia_confiante=av["acuracia_confiante"],
            fracao_confiante=av["fracao_confiante"],
            acuracia_referencia=referencia,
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
            **{k: feats[k] for k in ("elo_mandante", "elo_visitante", "forma_mandante", "forma_visitante")},
        ),
    )
