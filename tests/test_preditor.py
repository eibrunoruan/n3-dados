import numpy as np
import pandas as pd
import pytest

from app.models.features import FEATURES, calcular_features
from app.models.preditor import (
    CLASSES,
    avaliar,
    dividir_treino_teste,
    escolher_limiar_empate,
    palpite_com_empate,
    treinar_final,
)
from app.models.repositorio import carregar_partidas


@pytest.fixture(scope="module")
def dados():
    return calcular_features(carregar_partidas())[0]


def test_divisao_temporal(dados):
    treino, teste = dividir_treino_teste(dados)
    assert treino.temporada.min() == 2006 and treino.temporada.max() == 2023
    assert (teste.temporada == 2024).all() and len(teste) == 380


def test_avaliacao_compara_cinco_modelos(dados):
    res = avaliar(dados)
    assert list(res.metricas.modelo) == [
        "Sempre o mandante",
        "Sorteio por frequência",
        "Regressão logística",
        "Logística + regra de empate",
        "Random Forest",
    ]
    assert (res.metricas.acertos + res.metricas.erros == 380).all()
    assert res.metricas.acuracia.between(0, 1).all()
    mand = res.metricas.set_index("modelo").loc["Sempre o mandante", "acuracia"]
    assert mand == pytest.approx(180 / 380)
    assert np.isnan(res.metricas.set_index("modelo").loc["Sorteio por frequência", "log_loss"])
    assert sum(map(sum, res.matrizes["Regressão logística"])) == 380
    assert list(res.coeficientes.index) == FEATURES and list(res.coeficientes.columns) == CLASSES
    assert np.allclose(res.previsoes[["p_E", "p_M", "p_V"]].sum(axis=1), 1)
    assert 0 <= res.fracao_confiante <= 1


def test_modelo_final_usa_2024(dados):
    modelo = treinar_final(dados)
    assert list(modelo.classes_) == CLASSES


def test_avaliacao_compara_logistica_com_regra_do_mandante(dados):
    res = avaliar(dados)
    p = res.previsoes
    conf = p[["p_E", "p_M", "p_V"]].max(axis=1) >= 0.55
    assert (conf.sum(), (p.previsto[conf] == "M").sum()) == (res.jogos_confiantes, res.confiantes_palpite_mandante)
    disc = p.previsto != "M"
    assert res.acuracia_mandante_confiante == pytest.approx((p.resultado[conf] == "M").mean())
    assert res.pct_mandante_vence_confiante == pytest.approx((p.resultado[conf] == "M").mean())
    assert res.pct_mandante_vence_resto == pytest.approx((p.resultado[~conf] == "M").mean())
    assert res.jogos_discordantes == disc.sum()
    assert res.acertos_modelo_discordantes == (p.previsto[disc] == p.resultado[disc]).sum()
    assert res.acertos_mandante_discordantes == (p.resultado[disc] == "M").sum()
    assert res.empates_previstos == (p.previsto == "E").sum()
    assert res.acertos_modelo_discordantes <= res.jogos_discordantes
    assert res.total_jogos == 380


def test_avaliacao_devolve_frequencias_do_treino(dados):
    res = avaliar(dados)
    treino, _ = dividir_treino_teste(dados)
    esperado = treino.resultado.value_counts(normalize=True)
    assert set(res.frequencias_treino) == set(CLASSES)
    for c in CLASSES:
        assert res.frequencias_treino[c] == pytest.approx(esperado[c])
    assert sum(res.frequencias_treino.values()) == pytest.approx(1)


def _probs(linhas):
    return pd.DataFrame(linhas, columns=["p_E", "p_M", "p_V"])


def test_palpite_com_empate_casos_simples():
    probs = _probs([[0.30, 0.40, 0.30], [0.29, 0.40, 0.31], [0.29, 0.31, 0.40], [0.295, 0.35, 0.355]])
    assert list(palpite_com_empate(probs, 0.295)) == ["E", "M", "V", "E"]
    assert list(palpite_com_empate(probs, 0.35)) == ["M", "M", "V", "V"]


def test_limiar_de_empate_escolhido_em_2021_a_2023(dados):
    assert escolher_limiar_empate(dados) == 0.295


def test_limiar_de_empate_nao_vaza_o_resultado_de_2024(dados):
    alterado = dados.copy()
    alterado.loc[alterado.temporada == 2024, "resultado"] = "V"
    assert escolher_limiar_empate(alterado) == escolher_limiar_empate(dados)


def test_avaliacao_com_regra_de_empate_bate_com_o_experimento(dados):
    res = avaliar(dados)
    m = res.metricas.set_index("modelo")
    regra = m.loc["Logística + regra de empate"]
    assert (regra.acertos, regra.erros) == (181, 199)
    assert m.loc["Regressão logística", "acertos"] == 185 and m.loc["Sempre o mandante", "acertos"] == 180
    assert regra.log_loss == m.loc["Regressão logística", "log_loss"]
    assert res.matrizes["Logística + regra de empate"] == [[21, 78, 2], [22, 151, 7], [25, 65, 9]]
    assert res.limiar_empate == 0.295 and res.empates_previstos == 68
    assert res.acertos_por_resultado == {
        "M": {"jogos": 180, "acertos": 151},
        "E": {"jogos": 101, "acertos": 21},
        "V": {"jogos": 99, "acertos": 9},
    }
    assert sum(v["acertos"] for v in res.acertos_por_resultado.values()) == 181
    assert (res.jogos_confiantes, res.confiantes_palpite_mandante) == (122, 122)


def test_acuracia_na_validacao_com_e_sem_regra(dados):
    v = avaliar(dados).validacao_empate
    assert v["jogos"] == 1140
    assert (v["acertos_com_regra"], v["acertos_sem_regra"]) == (round(v["acuracia_com_regra"] * 1140), round(v["acuracia_sem_regra"] * 1140))
    assert v["acuracia_com_regra"] == pytest.approx(0.4798, abs=1e-4) and v["acuracia_sem_regra"] == pytest.approx(0.4772, abs=1e-4)


def test_previsoes_tem_palpite_com_e_sem_empate(dados):
    p = avaliar(dados).previsoes
    assert (p.previsto == "E").sum() == 68 and (p.previsto_sem_empate == "E").sum() == 0
    assert (p.previsto == p.resultado).sum() == 181 and (p.previsto_sem_empate == p.resultado).sum() == 185
