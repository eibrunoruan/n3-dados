from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.controllers.formato import num
from app.models.conteudo import ler_conteudo
from app.models.features import calcular_features
from app.models.preditor import PRIMEIRA_TEMPORADA_TREINO
from app.models.repositorio import carregar_bruto, carregar_partidas

# Convenção das faixas: intervalos fechados à esquerda e abertos à direita [a, b);
# a primeira faixa é "< primeiro corte" e a última é "≥ último corte".
_CORTES_ELO = [-300, -200, -100, 0, 100, 200, 300]
_CORTES_FORMA = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

_ARQUIVOS = {
    "Arquivo": [
        "campeonato-brasileiro-full.csv",
        "campeonato-brasileiro-gols.csv",
        "campeonato-brasileiro-cartoes.csv",
        "campeonato-brasileiro-estatisticas-full.csv",
    ],
    "Linhas": ["8.785", "9.861", "20.953", "17.570"],
    "Conteúdo": [
        "Jogos: data, rodada, times, placar, vencedor, arena, técnico, formação, estado",
        "Gols: partida, clube, atleta, minuto, tipo (pênalti / gol contra)",
        "Cartões: partida, clube, atleta, cartão, minuto",
        "Chutes, posse, passes, faltas e escanteios por time",
    ],
    "Cobertura": [
        "2003–2024",
        "2014–2024 (só descritivo)",
        "2014–2024 (só descritivo)",
        "Só cerca de 39% das linhas têm dados reais",
    ],
}
_NOMES_RESULTADO = {"M": "Mandante", "E": "Empate", "V": "Visitante"}


@dataclass
class Descoberta:
    subtitulo: str
    titulo_grafico: str
    texto: str
    tabela: pd.DataFrame


@dataclass
class DadosDados:
    fonte: str
    arquivos: pd.DataFrame
    perfil: pd.DataFrame
    resultados: Descoberta
    elo: Descoberta
    forma: Descoberta


def partidas_com_features() -> pd.DataFrame:
    return calcular_features(carregar_partidas())[0]


def perfil_qualidade() -> pd.DataFrame:
    bruto = carregar_bruto()
    vazio = bruto.apply(lambda c: c.str.strip() == "").mean() * 100
    return pd.DataFrame({"coluna": bruto.columns, "pct_vazio": vazio.to_numpy()})


def resultados_por_temporada(df: pd.DataFrame) -> pd.DataFrame:
    contagem = df.groupby(["temporada", "resultado"]).size().rename("jogos").reset_index()
    contagem["pct"] = contagem.jogos / contagem.groupby("temporada").jogos.transform("sum") * 100
    return contagem[["temporada", "resultado", "pct"]]


def _extremo(valor: float) -> str:
    return f"{valor:g}".replace(".", ",")


def _vitoria_por_faixa(valores: pd.Series, resultado: pd.Series, cortes: list, casas: int) -> pd.DataFrame:
    # Faixa sem jogos (jogos == 0) tem pct_vitoria_mandante = NaN (sem dados, não 0%).
    bordas = [-np.inf, *cortes, np.inf]
    rotulos = (
        [f"< {_extremo(cortes[0])}"]
        + [f"{num(a, casas)} a {num(b, casas)}" for a, b in zip(cortes[:-1], cortes[1:])]
        + [f"≥ {_extremo(cortes[-1])}"]
    )
    # round(9) tira o ruído de ponto flutuante (0,7 - 0,2 = 0,49999...) que jogaria o valor na faixa errada.
    faixa = pd.cut(valores.round(9), bins=bordas, labels=rotulos, right=False)
    agrupado = (resultado == "M").groupby(faixa, observed=False).agg(["mean", "size"])
    return pd.DataFrame(
        {
            "faixa": rotulos,
            "pct_vitoria_mandante": (agrupado["mean"] * 100).to_numpy(),
            "jogos": agrupado["size"].to_numpy(),
        }
    )


def _desde_2006(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.temporada >= PRIMEIRA_TEMPORADA_TREINO]


def vitoria_por_diff_elo(df: pd.DataFrame) -> pd.DataFrame:
    d = _desde_2006(df)
    return _vitoria_por_faixa(d.diff_elo, d.resultado, _CORTES_ELO, 0)


def vitoria_por_forma(df: pd.DataFrame) -> pd.DataFrame:
    d = _desde_2006(df)
    return _vitoria_por_faixa(d.forma_mandante - d.forma_visitante, d.resultado, _CORTES_FORMA, 1)


def vitoria_forma_parecida(df: pd.DataFrame) -> tuple[float, int]:
    """% de vitórias do mandante e nº de jogos com |diferença de forma| < 0,5 (desde 2006)."""
    d = _desde_2006(df)
    parecida = (d.forma_mandante - d.forma_visitante).round(9).abs() < 0.5
    return float((d.resultado[parecida] == "M").mean() * 100), int(parecida.sum())


def _pct_da_faixa(tabela: pd.DataFrame, faixa: str) -> float:
    return tabela.set_index("faixa").pct_vitoria_mandante[faixa]


def _descoberta_resultados(partidas: pd.DataFrame) -> Descoberta:
    por_temporada = resultados_por_temporada(partidas)
    mandante = por_temporada[por_temporada.resultado == "M"].pct
    titulo = "O mandante vence quase metade dos jogos"
    texto = ler_conteudo(
        "dados_resultados",
        primeira=partidas.temporada.min(),
        ultima=partidas.temporada.max(),
        minimo=num(mandante.min(), 1),
        maximo=num(mandante.max(), 1),
        media=num(mandante.mean(), 1),
    )
    tabela = por_temporada.replace({"resultado": _NOMES_RESULTADO})
    return Descoberta(titulo, titulo, texto, tabela)


def _descoberta_elo(partidas: pd.DataFrame) -> Descoberta:
    tabela = vitoria_por_diff_elo(partidas)
    pct_visitante_forte = num(_pct_da_faixa(tabela, "-200 a -100"), 0)
    pct_mandante_forte = num(_pct_da_faixa(tabela, "100 a 200"), 0)
    pontas = tabela.jogos.iloc[[0, 1, -2, -1]]
    texto = ler_conteudo(
        "dados_elo",
        pct_visitante_forte=pct_visitante_forte,
        pct_mandante_forte=pct_mandante_forte,
        jogos_minimo=pontas.min(),
        jogos_maximo=pontas.max(),
    )
    subtitulo = "Quanto mais forte o mandante, mais ele vence"
    titulo = f"{subtitulo}: de {pct_visitante_forte}% a {pct_mandante_forte}%"
    return Descoberta(subtitulo, titulo, texto, tabela)


def _descoberta_forma(partidas: pd.DataFrame) -> Descoberta:
    tabela = vitoria_por_forma(partidas)
    texto = ler_conteudo(
        "dados_forma",
        pct_parecida=num(vitoria_forma_parecida(partidas)[0], 0),
        pct_melhor=num(_pct_da_faixa(tabela, "1,5 a 2,0"), 0),
        jogos_inferior=tabela.jogos.iloc[0],
        jogos_superior=tabela.jogos.iloc[-1],
    )
    titulo = "Chegar em boa fase ajuda, mas pesa menos que a força do time"
    return Descoberta(titulo, titulo, texto, tabela)


def dados_da_pagina() -> DadosDados:
    partidas = partidas_com_features()
    return DadosDados(
        fonte=ler_conteudo("dados_fonte"),
        arquivos=pd.DataFrame(_ARQUIVOS),
        perfil=perfil_qualidade(),
        resultados=_descoberta_resultados(partidas),
        elo=_descoberta_elo(partidas),
        forma=_descoberta_forma(partidas),
    )
