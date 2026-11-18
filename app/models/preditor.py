from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.models.features import FEATURES

PRIMEIRA_TEMPORADA_TREINO = 2006
TEMPORADA_TESTE = 2024
CLASSES = ["E", "M", "V"]
LIMIAR_CONFIANCA = 0.55

_SORTEIO = "Sorteio por frequência"
_LOGISTICA = "Regressão logística"


@dataclass
class ResultadoAvaliacao:
    metricas: pd.DataFrame
    matrizes: dict[str, list[list[int]]]
    previsoes: pd.DataFrame
    coeficientes: pd.DataFrame
    acuracia_confiante: float
    fracao_confiante: float


def dividir_treino_teste(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    treino = df[(df.temporada >= PRIMEIRA_TEMPORADA_TREINO) & (df.temporada < TEMPORADA_TESTE)]
    teste = df[df.temporada == TEMPORADA_TESTE]
    return treino, teste


def _criar_logistica() -> Pipeline:
    return Pipeline([("escala", StandardScaler()), ("logistica", LogisticRegression(max_iter=1000))])


def criar_modelos() -> dict[str, BaseEstimator]:
    return {
        "Sempre o mandante": DummyClassifier(strategy="prior"),
        _SORTEIO: DummyClassifier(strategy="stratified", random_state=42),
        _LOGISTICA: _criar_logistica(),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42),
    }


def avaliar(df: pd.DataFrame) -> ResultadoAvaliacao:
    treino, teste = dividir_treino_teste(df)
    x_treino, y_treino = treino[FEATURES], treino.resultado
    x_teste, y_teste = teste[FEATURES], teste.resultado

    linhas = []
    matrizes = {}
    logistica = None
    for nome, modelo in criar_modelos().items():
        modelo.fit(x_treino, y_treino)
        previsto = modelo.predict(x_teste)
        perda = np.nan if nome == _SORTEIO else log_loss(y_teste, modelo.predict_proba(x_teste), labels=CLASSES)
        linhas.append({"modelo": nome, "acuracia": accuracy_score(y_teste, previsto), "log_loss": perda})
        matrizes[nome] = confusion_matrix(y_teste, previsto, labels=CLASSES).tolist()
        if nome == _LOGISTICA:
            logistica = modelo

    probs = pd.DataFrame(logistica.predict_proba(x_teste), columns=[f"p_{c}" for c in logistica.classes_], index=teste.index)
    previsoes = pd.concat([teste[["mandante", "visitante", "data_hora", "resultado"]], probs], axis=1)
    previsoes["previsto"] = logistica.predict(x_teste)

    confiante = probs.max(axis=1) >= LIMIAR_CONFIANCA
    acuracia_confiante = (
        float((previsoes.previsto[confiante] == previsoes.resultado[confiante]).mean()) if confiante.any() else float("nan")
    )
    coeficientes = pd.DataFrame(logistica[-1].coef_.T, index=FEATURES, columns=logistica.classes_)

    return ResultadoAvaliacao(
        metricas=pd.DataFrame(linhas),
        matrizes=matrizes,
        previsoes=previsoes,
        coeficientes=coeficientes,
        acuracia_confiante=acuracia_confiante,
        fracao_confiante=float(confiante.mean()),
    )


def treinar_final(df: pd.DataFrame) -> Pipeline:
    dados = df[(df.temporada >= PRIMEIRA_TEMPORADA_TREINO) & (df.temporada <= TEMPORADA_TESTE)]
    return _criar_logistica().fit(dados[FEATURES], dados.resultado)
