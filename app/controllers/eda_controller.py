import numpy as np
import pandas as pd

from app.models.features import calcular_features
from app.models.preditor import PRIMEIRA_TEMPORADA_TREINO
from app.models.repositorio import carregar_bruto, carregar_partidas

# Convenção das faixas: intervalos fechados à esquerda e abertos à direita [a, b);
# os extremos são abertos ("< primeiro corte" e "> último corte"; o último corte
# pertence à faixa "> ...").
_CORTES_ELO = [-300, -200, -100, 0, 100, 200, 300]
_CORTES_FORMA = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]


def partidas_com_features() -> pd.DataFrame:
    return calcular_features(carregar_partidas())[0]


def perfil_qualidade() -> pd.DataFrame:
    bruto = carregar_bruto()
    vazio = bruto.apply(lambda c: c.str.strip() == "").mean() * 100
    return pd.DataFrame(
        {"coluna": bruto.columns, "tipo": [str(t) for t in bruto.dtypes], "pct_vazio": vazio.to_numpy()}
    )


def resultados_por_temporada(df: pd.DataFrame) -> pd.DataFrame:
    contagem = df.groupby(["temporada", "resultado"]).size().rename("jogos").reset_index()
    contagem["pct"] = contagem.jogos / contagem.groupby("temporada").jogos.transform("sum") * 100
    return contagem[["temporada", "resultado", "pct"]]


def _numero(valor: float, casas: int) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _extremo(valor: float) -> str:
    return f"{valor:g}".replace(".", ",")


def _vitoria_por_faixa(valores: pd.Series, resultado: pd.Series, cortes: list, casas: int) -> pd.DataFrame:
    # Faixa sem jogos (jogos == 0) tem pct_vitoria_mandante = NaN (sem dados, não 0%).
    bordas = [-np.inf, *cortes, np.inf]
    rotulos = (
        [f"< {_extremo(cortes[0])}"]
        + [f"{_numero(a, casas)} a {_numero(b, casas)}" for a, b in zip(cortes[:-1], cortes[1:])]
        + [f"> {_extremo(cortes[-1])}"]
    )
    faixa = pd.cut(valores, bins=bordas, labels=rotulos, right=False)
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
