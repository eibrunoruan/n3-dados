from dataclasses import dataclass

from app.controllers.formato import num
from app.models import features, preditor
from app.models.conteudo import ler_conteudo


@dataclass
class DadosModelagem:
    tipo_tarefa: str
    intro_elo: str
    parametros_elo: str
    variaveis: str
    legenda_variaveis: str
    treino_teste: str


def parametros_modelo() -> dict:
    """Constantes do Elo, das variáveis e da divisão treino/teste, para preencher os textos."""
    nomes_features = ["ELO_INICIAL", "K", "VANTAGEM_MANDO", "REGRESSAO_TEMPORADA", "JANELA_FORMA",
                      "JANELA_MANDO", "PPG_PADRAO", "FEATURES"]
    nomes_preditor = ["PRIMEIRA_TEMPORADA_TREINO", "TEMPORADA_TESTE", "LIMIAR_CONFIANCA"]
    return {n: getattr(features, n) for n in nomes_features} | {n: getattr(preditor, n) for n in nomes_preditor}


def dados_da_pagina() -> DadosModelagem:
    p = parametros_modelo()
    return DadosModelagem(
        tipo_tarefa=ler_conteudo("modelagem_tipo"),
        intro_elo=ler_conteudo("modelagem_elo", **p),
        parametros_elo=ler_conteudo("modelagem_elo_parametros", **p),
        variaveis=ler_conteudo("modelagem_variaveis", **p),
        legenda_variaveis=ler_conteudo("modelagem_legenda_variaveis", ppg=num(p["PPG_PADRAO"], 2)),
        treino_teste=ler_conteudo("modelagem_treino_teste", ultima_treino=p["TEMPORADA_TESTE"] - 1, **p),
    )
