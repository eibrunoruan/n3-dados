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
