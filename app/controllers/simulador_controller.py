from dataclasses import dataclass

import pandas as pd

from app import config
from app.models.artefatos import carregar_simulador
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
    )
