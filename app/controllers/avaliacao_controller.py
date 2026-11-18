from dataclasses import dataclass

import pandas as pd

from app import config
from app.controllers.formato import frase_confiantes, num, pct
from app.models.artefatos import carregar_avaliacao
from app.models.conteudo import ler_conteudo
from app.models.features import ELO_INICIAL
from app.models.preditor import TEMPORADAS_VALIDACAO
from app.models.repositorio import carregar_partidas

_NOMES_CLASSES = {"E": "Empate", "M": "Mandante", "V": "Visitante"}
_SEM_REGRA = "Regressão logística"
_COM_REGRA = "Logística + regra de empate"
FILTROS_JOGOS = ["Todos", "Acertou", "Errou"]


@dataclass
class DadosAvaliacao:
    metricas: pd.DataFrame
    texto_comparacao: str
    texto_empates: str
    resumo_acertos: str
    acertos_por_resultado: pd.DataFrame
    rotulo_confianca: str
    valor_confianca: str
    ajuda_confianca: str
    texto_confianca: str
    matriz: list[list[int]]
    matriz_sem_regra: list[list[int]]
    coeficientes: pd.DataFrame
    variavel_mais_forte: str
    texto_coeficientes: str
    texto_limitacoes: str


def variavel_mais_forte(coeficientes: pd.DataFrame) -> tuple[str, str, float]:
    """Variável, classe e valor do coeficiente de maior valor absoluto."""
    empilhado = coeficientes.stack()
    variavel, classe = empilhado.abs().idxmax()
    return variavel, classe, float(empilhado[(variavel, classe)])


def frase_empates(empates: int, acertos: int, total: int) -> str:
    if empates == 0:
        return f"não previu nenhum empate em 2024 (0 de {total})"
    plural = "empate" if empates == 1 else "empates"
    return f"previu {empates} {plural} em 2024 ({empates} de {total}) e acertou só {acertos}"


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


def _acertos_por_resultado_para_grafico(acertos_por_resultado: dict) -> pd.DataFrame:
    linhas = []
    for classe, valores in acertos_por_resultado.items():
        linhas.append({"resultado": _NOMES_CLASSES[classe], "situação": "Acertou", "jogos": valores["acertos"]})
        linhas.append({"resultado": _NOMES_CLASSES[classe], "situação": "Errou", "jogos": valores["jogos"] - valores["acertos"]})
    return pd.DataFrame(linhas)


def jogos_2024(filtro: str = "Todos") -> pd.DataFrame:
    """Os jogos de 2024 com o palpite do modelo, já nas colunas de exibição; filtro: Todos, Acertou ou Errou."""
    if filtro not in FILTROS_JOGOS:
        raise ValueError(f"Filtro inválido: {filtro}.")
    previsoes = carregar_avaliacao(config.ARTEFATOS)["previsoes"]
    chaves = ["mandante", "visitante", "data_hora"]
    jogos = previsoes.merge(carregar_partidas()[chaves + ["gols_mandante", "gols_visitante"]], on=chaves).sort_values("data_hora")
    acertou = jogos.previsto == jogos.resultado
    if filtro != "Todos":
        jogos, acertou = jogos[acertou == (filtro == "Acertou")], acertou[acertou == (filtro == "Acertou")]
    return pd.DataFrame(
        {
            "Data": jogos.data_hora.dt.strftime("%d/%m/%Y"),
            "Jogo": jogos.mandante + " x " + jogos.visitante,
            "Placar": jogos.gols_mandante.astype(str) + " x " + jogos.gols_visitante.astype(str),
            "Resultado": jogos.resultado.map(_NOMES_CLASSES),
            "Palpite": jogos.previsto.map(_NOMES_CLASSES),
            "Acertou?": acertou.map({True: "✅", False: "❌"}),
        }
    ).reset_index(drop=True)


def _texto_empates(av: dict, metricas: pd.DataFrame) -> str:
    inicio, fim = TEMPORADAS_VALIDACAO
    matriz_sem, matriz_com = av["matrizes"][_SEM_REGRA], av["matrizes"][_COM_REGRA]
    return ler_conteudo(
        "avaliacao_empates",
        p_max_empate=pct(av["previsoes"].p_E.max()),
        limiar=pct(av["limiar_empate"]),
        validacao_inicio=inicio,
        validacao_fim=fim,
        empates_previstos=av["empates_previstos"],
        acertos_empates=av["acertos_por_resultado"]["E"]["acertos"],
        acertos_sem=metricas.loc[_SEM_REGRA, "acertos"],
        acertos_com=metricas.loc[_COM_REGRA, "acertos"],
        acertos_ref=metricas.loc["Sempre o mandante", "acertos"],
        m_sem=matriz_sem[1][1],
        m_com=matriz_com[1][1],
        v_sem=matriz_sem[2][2],
        v_com=matriz_com[2][2],
    )


def dados_da_pagina() -> DadosAvaliacao:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    av = carregar_avaliacao(config.ARTEFATOS)
    metricas = av["metricas"].set_index("modelo")
    logistica = metricas.loc[_SEM_REGRA]
    referencia = metricas.loc["Sempre o mandante"]
    variavel, classe, valor = variavel_mais_forte(av["coeficientes"])
    forte, demais = _forca_relativa(av["coeficientes"], variavel)
    freq = av["frequencias_treino"]
    return DadosAvaliacao(
        metricas=av["metricas"][["modelo", "acuracia", "acertos", "erros", "log_loss"]].rename(
            columns={"modelo": "Modelo", "acuracia": "Acurácia", "acertos": "Acertos", "erros": "Erros",
                     "log_loss": "Log-loss (menor é melhor)"}
        ),
        texto_empates=_texto_empates(av, metricas),
        resumo_acertos=ler_conteudo(
            "evidencia_acertos",
            acertos=metricas.loc[_COM_REGRA, "acertos"],
            erros=metricas.loc[_COM_REGRA, "erros"],
            total=av["total_jogos"],
        ),
        acertos_por_resultado=_acertos_por_resultado_para_grafico(av["acertos_por_resultado"]),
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
            f"Nos jogos confiantes, {frase_confiantes(av['jogos_confiantes'], av['confiantes_palpite_mandante'])}."
        ),
        texto_confianca=ler_conteudo(
            "avaliacao_confianca",
            concordam=av["total_jogos"] - av["jogos_discordantes"],
            total=av["total_jogos"],
            discordantes=av["jogos_discordantes"],
            acertos_modelo=av["acertos_modelo_discordantes"],
            acertos_mandante=av["acertos_mandante_discordantes"],
            frase_confiantes=frase_confiantes(av["jogos_confiantes"], av["confiantes_palpite_mandante"]),
            limiar=pct(av["limiar"], 0),
            fracao=pct(av["fracao_confiante"]),
            pct_conf=pct(av["pct_mandante_vence_confiante"]),
            pct_resto=pct(av["pct_mandante_vence_resto"]),
            acuracia_mandante_confiante=pct(av["acuracia_mandante_confiante"]),
            acuracia_confiante=pct(av["acuracia_confiante"]),
        ),
        matriz=av["matrizes"][_COM_REGRA],
        matriz_sem_regra=av["matrizes"][_SEM_REGRA],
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
            frase_empates=frase_empates(
                av["empates_previstos"], av["acertos_por_resultado"]["E"]["acertos"], av["total_jogos"]
            ),
            elo_inicial=num(ELO_INICIAL, 0),
        ),
    )
