import json

import pandas as pd
import pytest

from app.models.features import FEATURES, PPG_PADRAO, EstadoTimes, calcular_features
from app.models.repositorio import carregar_partidas


def _jogos(linhas):  # (temporada, mandante, visitante, resultado)
    return pd.DataFrame([{"temporada": t, "mandante": m, "visitante": v, "resultado": r,
                          "data_hora": pd.Timestamp("2010-05-01") + pd.Timedelta(days=i)}
                         for i, (t, m, v, r) in enumerate(linhas)])


def test_elo_apos_vitoria_do_mandante():
    _, est = calcular_features(_jogos([(2010, "A", "B", "M")]))
    assert est.elo["A"] == pytest.approx(1508.29, abs=0.01)
    assert est.elo["B"] == pytest.approx(1491.71, abs=0.01)


def test_regressao_entre_temporadas():
    df, _ = calcular_features(_jogos([(2010, "A", "B", "M"), (2011, "A", "B", "E")]))
    assert df.loc[1, "elo_mandante"] == pytest.approx(1505.53, abs=0.01)


def test_forma_usa_ultimos_5_jogos():
    linhas = [(2010, "A", f"X{i}", r) for i, r in enumerate("MMEVMM")] + [(2010, "A", "B", "E")]
    df, _ = calcular_features(_jogos(linhas))
    assert df.iloc[-1]["forma_mandante"] == pytest.approx(2.0)   # M,E,V,M,M → 10/5


def test_time_sem_historico():
    df, _ = calcular_features(_jogos([(2010, "Novo", "Outro", "V")]))
    linha = df.iloc[0]
    assert linha["elo_mandante"] == 1500.0 and linha["diff_elo"] == 0.0
    assert linha["forma_mandante"] == PPG_PADRAO and linha["casa_mandante"] == PPG_PADRAO
    assert not df[FEATURES].isna().any().any()


def test_sem_vazamento_resultado_do_jogo_nao_altera_suas_features():
    linhas = [(2010, "A", "B", "M"), (2010, "B", "A", "V"), (2010, "A", "B", "M")]
    df1, _ = calcular_features(_jogos(linhas))
    df2, _ = calcular_features(_jogos(linhas[:-1] + [(2010, "A", "B", "V")]))
    pd.testing.assert_series_equal(df1.iloc[-1][FEATURES], df2.iloc[-1][FEATURES])


def test_estado_serializa_ida_e_volta():
    _, est = calcular_features(_jogos([(2010, "A", "B", "M")]))
    assert EstadoTimes.from_dict(json.loads(json.dumps(est.to_dict()))) == est


def test_dataset_real_sem_nan():
    df, _ = calcular_features(carregar_partidas())
    assert not df[FEATURES].isna().any().any() and len(df) == 8785
