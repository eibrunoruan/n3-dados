import numpy as np
import pytest

from app.models.features import FEATURES, calcular_features
from app.models.preditor import CLASSES, avaliar, dividir_treino_teste, treinar_final
from app.models.repositorio import carregar_partidas


@pytest.fixture(scope="module")
def dados():
    return calcular_features(carregar_partidas())[0]


def test_divisao_temporal(dados):
    treino, teste = dividir_treino_teste(dados)
    assert treino.temporada.min() == 2006 and treino.temporada.max() == 2023
    assert (teste.temporada == 2024).all() and len(teste) == 380


def test_avaliacao_compara_quatro_modelos(dados):
    res = avaliar(dados)
    assert list(res.metricas.modelo) == ["Sempre o mandante", "Sorteio por frequência", "Regressão logística", "Random Forest"]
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
