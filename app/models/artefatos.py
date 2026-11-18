import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.config import ARTEFATOS
from app.models.features import EstadoTimes
from app.models.preditor import LIMIAR_CONFIANCA, ResultadoAvaliacao

_CAMPOS_CONFIANCA = [
    "acuracia_mandante_confiante",
    "pct_mandante_vence_confiante",
    "pct_mandante_vence_resto",
    "jogos_discordantes",
    "acertos_modelo_discordantes",
    "acertos_mandante_discordantes",
    "empates_previstos",
    "total_jogos",
    "jogos_confiantes",
    "confiantes_palpite_mandante",
    "limiar_empate",
    "validacao_empate",
    "acertos_por_resultado",
    "frequencias_treino",
]
_COLUNAS_METRICAS = ["modelo", "acuracia", "log_loss", "acertos", "erros"]
_AVALIACAO = "avaliacao.json"
_PREVISOES = "previsoes_2024.csv"
_MODELO = "modelo_final.joblib"
_ESTADO = "estado_times.json"


class ArtefatosAusentes(Exception):
    pass


def _nan_para_none(valor):
    if isinstance(valor, float) and math.isnan(valor):
        return None
    if isinstance(valor, dict):
        return {k: _nan_para_none(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_nan_para_none(v) for v in valor]
    return valor


def _escrever_json(caminho: Path, dados: dict) -> None:
    caminho.write_text(json.dumps(_nan_para_none(dados), ensure_ascii=False, indent=2), encoding="utf-8")


def salvar(
    resultado: ResultadoAvaliacao,
    modelo: Pipeline,
    estado: EstadoTimes,
    times_2024: list[str],
    destino: Path = ARTEFATOS,
) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    _escrever_json(
        destino / _AVALIACAO,
        {
            "metricas": resultado.metricas.to_dict(orient="records"),
            "matrizes": resultado.matrizes,
            "coeficientes": resultado.coeficientes.to_dict(orient="split"),
            "acuracia_confiante": resultado.acuracia_confiante,
            "fracao_confiante": resultado.fracao_confiante,
            "limiar": LIMIAR_CONFIANCA,
            **{campo: getattr(resultado, campo) for campo in _CAMPOS_CONFIANCA},
        },
    )
    resultado.previsoes.to_csv(destino / _PREVISOES, index=False)
    joblib.dump(modelo, destino / _MODELO)
    _escrever_json(destino / _ESTADO, {"estado": estado.to_dict(), "times_2024": times_2024})


def _exigir(origem: Path, nomes: list[str]) -> None:
    faltando = [n for n in nomes if not (origem / n).exists()]
    if faltando:
        raise ArtefatosAusentes(
            f"Artefatos ausentes em {origem}: {', '.join(faltando)}. Rode `uv run python scripts/treinar.py`."
        )


def _exigir_atualizados(dados: dict) -> None:
    colunas_ok = all(set(_COLUNAS_METRICAS) <= set(linha) for linha in dados.get("metricas", []))
    if not colunas_ok or any(c not in dados for c in _CAMPOS_CONFIANCA):
        raise ArtefatosAusentes(
            "Artefatos desatualizados: faltam campos da avaliação. Rode `uv run python scripts/treinar.py`."
        )


def carregar_avaliacao(origem: Path = ARTEFATOS) -> dict:
    """Chaves: metricas (DataFrame, com acertos e erros), matrizes, coeficientes (DataFrame), acuracia_confiante, fracao_confiante, limiar, os campos de _CAMPOS_CONFIANCA e previsoes (DataFrame)."""
    _exigir(origem, [_AVALIACAO, _PREVISOES])
    dados = json.loads((origem / _AVALIACAO).read_text(encoding="utf-8"))
    _exigir_atualizados(dados)
    dados["metricas"] = pd.DataFrame(dados["metricas"], columns=_COLUNAS_METRICAS
    ).astype({"acuracia": float, "log_loss": float, "acertos": int, "erros": int})
    dados["coeficientes"] = pd.DataFrame(**dados["coeficientes"])
    dados["previsoes"] = pd.read_csv(origem / _PREVISOES, parse_dates=["data_hora"])
    return dados


def carregar_simulador(origem: Path = ARTEFATOS) -> tuple[Pipeline, EstadoTimes, list[str]]:
    _exigir(origem, [_MODELO, _ESTADO])
    modelo = joblib.load(origem / _MODELO)
    dados = json.loads((origem / _ESTADO).read_text(encoding="utf-8"))
    return modelo, EstadoTimes.from_dict(dados["estado"]), dados["times_2024"]
