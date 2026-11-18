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
TEMPORADAS_VALIDACAO = (2021, 2023)
LIMIARES_EMPATE = np.arange(0.20, 0.36, 0.005)

_SORTEIO = "Sorteio por frequência"
_LOGISTICA = "Regressão logística"
_LOGISTICA_EMPATE = "Logística + regra de empate"


@dataclass
class ResultadoAvaliacao:
    metricas: pd.DataFrame
    matrizes: dict[str, list[list[int]]]
    previsoes: pd.DataFrame
    coeficientes: pd.DataFrame
    acuracia_confiante: float
    fracao_confiante: float
    acuracia_mandante_confiante: float
    pct_mandante_vence_confiante: float
    pct_mandante_vence_resto: float
    jogos_discordantes: int
    acertos_modelo_discordantes: int
    acertos_mandante_discordantes: int
    empates_previstos: int
    total_jogos: int
    jogos_confiantes: int
    confiantes_palpite_mandante: int
    limiar_empate: float
    validacao_empate: dict[str, float]
    acertos_por_resultado: dict[str, dict[str, int]]
    frequencias_treino: dict[str, float]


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


def _tabela_de_probabilidades(modelo: BaseEstimator, x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(modelo.predict_proba(x), columns=[f"p_{c}" for c in modelo.classes_], index=x.index)


def palpite_com_empate(probs: pd.DataFrame, limiar: float) -> pd.Series:
    """Empate se p_E >= limiar; senão o lado (mandante ou visitante) de maior probabilidade."""
    lado = np.where(probs.p_M >= probs.p_V, "M", "V")
    return pd.Series(np.where(probs.p_E >= limiar, "E", lado), index=probs.index)


def _probabilidades_validacao(df: pd.DataFrame):
    """Logística treinada só antes da validação; devolve o modelo, os jogos de validação e as probabilidades."""
    inicio, fim = TEMPORADAS_VALIDACAO
    treino = df[(df.temporada >= PRIMEIRA_TEMPORADA_TREINO) & (df.temporada < inicio)]
    validacao = df[(df.temporada >= inicio) & (df.temporada <= fim)]
    modelo = _criar_logistica().fit(treino[FEATURES], treino.resultado)
    return modelo, validacao, _tabela_de_probabilidades(modelo, validacao[FEATURES])


def escolher_limiar_empate(df: pd.DataFrame) -> float:
    """Limiar de maior acurácia em 2021–2023, com a logística treinada só antes disso (nunca vê 2024)."""
    _, validacao, probs = _probabilidades_validacao(df)
    acuracias = [accuracy_score(validacao.resultado, palpite_com_empate(probs, l)) for l in LIMIARES_EMPATE]
    return round(float(LIMIARES_EMPATE[int(np.argmax(acuracias))]), 3)


def acuracia_validacao(df: pd.DataFrame, limiar: float) -> dict[str, float]:
    """Acurácia em 2021–2023 com e sem a regra de empate (mesmo modelo da escolha do limiar)."""
    modelo, validacao, probs = _probabilidades_validacao(df)
    y = validacao.resultado
    return {
        "jogos": len(y),
        "acuracia_com_regra": float(accuracy_score(y, palpite_com_empate(probs, limiar))),
        "acuracia_sem_regra": float(accuracy_score(y, modelo.predict(validacao[FEATURES]))),
        "acertos_com_regra": int((palpite_com_empate(probs, limiar) == y).sum()),
        "acertos_sem_regra": int((modelo.predict(validacao[FEATURES]) == y).sum()),
    }


def _acertos_por_resultado(previsoes: pd.DataFrame) -> dict[str, dict[str, int]]:
    acertou = previsoes.previsto == previsoes.resultado
    return {
        c: {"jogos": int((previsoes.resultado == c).sum()), "acertos": int(acertou[previsoes.resultado == c].sum())}
        for c in ["M", "E", "V"]
    }


def _linha_de_metricas(nome: str, y: pd.Series, previsto, perda: float) -> dict:
    acertos = int((y.to_numpy() == previsto).sum())
    return {"modelo": nome, "acuracia": accuracy_score(y, previsto), "log_loss": perda, "acertos": acertos, "erros": len(y) - acertos}


def avaliar(df: pd.DataFrame) -> ResultadoAvaliacao:
    treino, teste = dividir_treino_teste(df)
    x_treino, y_treino = treino[FEATURES], treino.resultado
    x_teste, y_teste = teste[FEATURES], teste.resultado
    limiar_empate = escolher_limiar_empate(df)

    linhas = []
    matrizes = {}
    for nome, modelo in criar_modelos().items():
        modelo.fit(x_treino, y_treino)
        previsto = modelo.predict(x_teste)
        perda = np.nan if nome == _SORTEIO else log_loss(y_teste, modelo.predict_proba(x_teste), labels=CLASSES)
        linhas.append(_linha_de_metricas(nome, y_teste, previsto, perda))
        matrizes[nome] = confusion_matrix(y_teste, previsto, labels=CLASSES).tolist()
        if nome == _LOGISTICA:
            logistica = modelo
            probs = _tabela_de_probabilidades(logistica, x_teste)
            previsto_empate = palpite_com_empate(probs, limiar_empate)
            # as probabilidades não mudam: só a regra de decisão
            linhas.append(_linha_de_metricas(_LOGISTICA_EMPATE, y_teste, previsto_empate.to_numpy(), linhas[-1]["log_loss"]))
            matrizes[_LOGISTICA_EMPATE] = confusion_matrix(y_teste, previsto_empate, labels=CLASSES).tolist()

    previsoes = pd.concat([teste[["mandante", "visitante", "data_hora", "resultado"]], probs], axis=1)
    previsoes["previsto"] = previsto_empate
    previsoes["previsto_sem_empate"] = logistica.predict(x_teste)

    confiante = probs.max(axis=1) >= LIMIAR_CONFIANCA
    acuracia_confiante = (
        float((previsoes.previsto[confiante] == previsoes.resultado[confiante]).mean()) if confiante.any() else float("nan")
    )
    mandante_venceu = previsoes.resultado == "M"
    pct_mandante_confiante = float(mandante_venceu[confiante].mean()) if confiante.any() else float("nan")
    pct_mandante_resto = float(mandante_venceu[~confiante].mean()) if (~confiante).any() else float("nan")
    discordante = previsoes.previsto != "M"
    modelo_acertou = previsoes.previsto == previsoes.resultado
    coeficientes = pd.DataFrame(logistica[-1].coef_.T, index=FEATURES, columns=logistica.classes_)

    return ResultadoAvaliacao(
        metricas=pd.DataFrame(linhas),
        matrizes=matrizes,
        previsoes=previsoes,
        coeficientes=coeficientes,
        acuracia_confiante=acuracia_confiante,
        fracao_confiante=float(confiante.mean()),
        # Na regra "sempre o mandante" acertar = o mandante vencer, então as duas taxas coincidem no subconjunto.
        acuracia_mandante_confiante=pct_mandante_confiante,
        pct_mandante_vence_confiante=pct_mandante_confiante,
        pct_mandante_vence_resto=pct_mandante_resto,
        jogos_discordantes=int(discordante.sum()),
        acertos_modelo_discordantes=int(modelo_acertou[discordante].sum()),
        acertos_mandante_discordantes=int(mandante_venceu[discordante].sum()),
        empates_previstos=int((previsoes.previsto == "E").sum()),
        total_jogos=len(previsoes),
        jogos_confiantes=int(confiante.sum()),
        confiantes_palpite_mandante=int((previsoes.previsto[confiante] == "M").sum()),
        limiar_empate=limiar_empate,
        validacao_empate=acuracia_validacao(df, limiar_empate),
        acertos_por_resultado=_acertos_por_resultado(previsoes),
        frequencias_treino={c: float(f) for c, f in y_treino.value_counts(normalize=True).items()},
    )


def treinar_final(df: pd.DataFrame) -> Pipeline:
    dados = df[(df.temporada >= PRIMEIRA_TEMPORADA_TREINO) & (df.temporada <= TEMPORADA_TESTE)]
    return _criar_logistica().fit(dados[FEATURES], dados.resultado)
