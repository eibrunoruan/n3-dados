from dataclasses import dataclass

import pandas as pd

from app import config
from app.models.artefatos import carregar_avaliacao, carregar_simulador
from app.controllers.formato import frase_confiantes, num, pct
from app.models.conteudo import ler_conteudo
from app.models.features import ELO_INICIAL, FEATURES, REGRESSAO_TEMPORADA, VANTAGEM_MANDO
from app.models.preditor import CLASSES, PRIMEIRA_TEMPORADA_TREINO, TEMPORADA_TESTE, TEMPORADAS_VALIDACAO, palpite_com_empate
from app.models.repositorio import carregar_partidas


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
    palpite: str


@dataclass
class Conferencia:
    acertou: bool
    texto: str


@dataclass
class DadosSimulador:
    times: list[str]
    indice_mandante: int
    indice_visitante: int
    texto_modelo: str
    texto_evidencia: str
    texto_recomendacao: str


def _indice(times: list[str], time: str, padrao: int) -> int:
    return times.index(time) if time in times else padrao


def dados_da_pagina() -> DadosSimulador:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    times = times_disponiveis()
    av = carregar_avaliacao(config.ARTEFATOS)
    metricas = av["metricas"].set_index("modelo")
    modelo = metricas.loc["Logística + regra de empate"]
    referencia = metricas.loc["Sempre o mandante"]
    inicio, fim = TEMPORADAS_VALIDACAO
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
            limiar_empate=pct(av["limiar_empate"]),
            validacao_inicio=inicio,
            validacao_fim=fim,
        ),
        texto_evidencia=ler_conteudo(
            "evidencia_acertos", acertos=int(modelo.acertos), erros=int(modelo.erros), total=av["total_jogos"]
        ),
        texto_recomendacao=ler_conteudo(
            "simulador_recomendacao",
            limiar=pct(av["limiar"], 0),
            fracao=pct(av["fracao_confiante"]),
            pct_conf=pct(av["pct_mandante_vence_confiante"]),
            pct_resto=pct(av["pct_mandante_vence_resto"]),
            frase_confiantes=frase_confiantes(av["jogos_confiantes"], av["confiantes_palpite_mandante"]),
            acertos_modelo_total=int(modelo.acertos),
            acuracia_logistica=pct(modelo.acuracia),
            acertos_referencia=int(referencia.acertos),
            acuracia_referencia=pct(referencia.acuracia),
            concordam=av["total_jogos"] - av["jogos_discordantes"],
            total=av["total_jogos"],
            discordantes=av["jogos_discordantes"],
            acertos_modelo=av["acertos_modelo_discordantes"],
            acertos_mandante=av["acertos_mandante_discordantes"],
        ),
    )


def _descrever(resultado: str, mandante: str, visitante: str) -> str:
    return {"M": f"vitória do {mandante}", "E": "empate", "V": f"vitória do {visitante}"}[resultado]


def conferir_jogo_2024(mandante: str, visitante: str) -> Conferencia | None:
    """Palpite do modelo de teste para o jogo real de 2024 com esse mando; None se não houve o jogo."""
    if mandante == visitante:
        raise ValueError("Escolha dois times diferentes.")
    previsoes = carregar_avaliacao(config.ARTEFATOS)["previsoes"]
    jogos = previsoes[(previsoes.mandante == mandante) & (previsoes.visitante == visitante)]
    if jogos.empty:
        return None
    jogo = jogos.iloc[0]
    partidas = carregar_partidas()
    real = partidas[(partidas.mandante == mandante) & (partidas.visitante == visitante) & (partidas.data_hora == jogo.data_hora)].iloc[0]
    acertou = bool(jogo.previsto == jogo.resultado)
    return Conferencia(
        acertou=acertou,
        texto=ler_conteudo(
            "simulador_conferencia",
            data=jogo.data_hora.strftime("%d/%m/%Y"),
            mandante=mandante,
            visitante=visitante,
            gols_mandante=real.gols_mandante,
            gols_visitante=real.gols_visitante,
            resultado=_descrever(jogo.resultado, mandante, visitante),
            p_mandante=pct(jogo.p_M),
            p_empate=pct(jogo.p_E),
            p_visitante=pct(jogo.p_V),
            previsto=_descrever(jogo.previsto, mandante, visitante),
            veredito="acertou" if acertou else "errou",
            primeira=PRIMEIRA_TEMPORADA_TREINO,
            ultima=TEMPORADA_TESTE,
        ),
    )


def times_disponiveis() -> list[str]:
    return carregar_simulador(config.ARTEFATOS)[2]


def prever_confronto(mandante: str, visitante: str) -> Previsao:
    if mandante == visitante:
        raise ValueError("Escolha dois times diferentes.")
    modelo, estado, times = carregar_simulador(config.ARTEFATOS)
    limiar_empate = carregar_avaliacao(config.ARTEFATOS)["limiar_empate"]
    for time in (mandante, visitante):
        if time not in times:
            raise ValueError(f"Time indisponível para previsão: {time}.")
    feats = estado.features_confronto(mandante, visitante)
    proba = modelo.predict_proba(pd.DataFrame([{f: feats[f] for f in FEATURES}]))[0]
    por_classe = dict(zip(modelo.classes_, proba))
    # CLASSES = ["E", "M", "V"]; mapeia pelo rótulo, não pela posição
    if sorted(CLASSES) != sorted(por_classe):
        raise RuntimeError(f"Classes do modelo inesperadas: {sorted(por_classe)}.")
    probs = pd.DataFrame([{f"p_{c}": p for c, p in por_classe.items()}])
    palpite = _descrever(palpite_com_empate(probs, limiar_empate).iloc[0], mandante, visitante)
    return Previsao(
        p_mandante=float(por_classe["M"]),
        p_empate=float(por_classe["E"]),
        p_visitante=float(por_classe["V"]),
        elo_mandante=feats["elo_mandante"],
        elo_visitante=feats["elo_visitante"],
        forma_mandante=feats["forma_mandante"],
        forma_visitante=feats["forma_visitante"],
        palpite=palpite,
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
