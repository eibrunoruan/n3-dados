import pandas as pd

from app.models.repositorio import carregar_partidas, temporada_de


def test_temporada_de_jan_fev_pertence_ao_ano_anterior():
    assert temporada_de(pd.Timestamp("2021-01-26")) == 2020
    assert temporada_de(pd.Timestamp("2021-02-25")) == 2020
    assert temporada_de(pd.Timestamp("2003-03-29")) == 2003
    assert temporada_de(pd.Timestamp("2024-12-08")) == 2024


def test_jogos_por_temporada():
    contagem = carregar_partidas().groupby("temporada").size()
    assert contagem[2003] == 552 and contagem[2005] == 462
    assert contagem[2016] == 379
    assert contagem[2020] == 380 and contagem[2021] == 380
    assert contagem[2024] == 380
    assert len(contagem) == 22


def test_ordenado_cronologicamente():
    df = carregar_partidas()
    assert df["data_hora"].is_monotonic_increasing


def test_resultado_derivado_do_placar():
    df = carregar_partidas()
    assert set(df["resultado"]) == {"M", "E", "V"}
    assert (df.loc[df.resultado == "M", "gols_mandante"] > df.loc[df.resultado == "M", "gols_visitante"]).all()
    assert (df.loc[df.resultado == "E", "gols_mandante"] == df.loc[df.resultado == "E", "gols_visitante"]).all()
    assert df[df.temporada == 2024]["resultado"].value_counts().to_dict() == {"M": 180, "E": 101, "V": 99}
