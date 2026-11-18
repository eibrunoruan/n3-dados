import json
import math

import pytest

from app.models.artefatos import ArtefatosAusentes, carregar_avaliacao, carregar_simulador, salvar
from app.models.features import calcular_features
from app.models.preditor import avaliar, treinar_final
from app.models.repositorio import carregar_partidas


def test_carregar_sem_artefatos(tmp_path):
    with pytest.raises(ArtefatosAusentes):
        carregar_avaliacao(tmp_path)
    with pytest.raises(ArtefatosAusentes):
        carregar_simulador(tmp_path)


def test_salvar_e_carregar(tmp_path):
    df = calcular_features(carregar_partidas())[0]
    res, modelo = avaliar(df), treinar_final(df)
    _, estado = calcular_features(carregar_partidas())
    salvar(res, modelo, estado, ["Flamengo", "Palmeiras"], tmp_path)
    av = carregar_avaliacao(tmp_path)
    assert len(av["previsoes"]) == 380 and av["limiar"] == 0.55
    assert str(av["previsoes"].data_hora.dtype).startswith("datetime64")
    assert math.isnan(av["metricas"].set_index("modelo").loc["Sorteio por frequência", "log_loss"])
    assert list(av["coeficientes"].index) == list(res.coeficientes.index)
    for campo in (
        "acuracia_mandante_confiante", "pct_mandante_vence_confiante", "pct_mandante_vence_resto",
        "jogos_discordantes", "acertos_modelo_discordantes", "acertos_mandante_discordantes",
        "empates_previstos", "total_jogos",
        "limiar_empate", "validacao_empate", "acertos_por_resultado", "jogos_confiantes", "confiantes_palpite_mandante",
    ):
        assert av[campo] == getattr(res, campo)
    assert list(av["metricas"].columns) == ["modelo", "acuracia", "log_loss", "acertos", "erros"]
    assert av["metricas"].acertos.tolist() == res.metricas.acertos.tolist()
    assert {"previsto", "previsto_sem_empate"} <= set(av["previsoes"].columns)
    assert av["previsoes"].previsto.tolist() == res.previsoes.previsto.tolist()
    assert av["frequencias_treino"] == res.frequencias_treino
    m, est, times = carregar_simulador(tmp_path)
    assert times == ["Flamengo", "Palmeiras"] and est.elo == estado.elo


def test_artefatos_antigos_pedem_para_rodar_treinar(tmp_path):
    antigo = {"metricas": [{"modelo": "X", "acuracia": 0.5, "log_loss": None}], "matrizes": {}, "limiar": 0.55}
    (tmp_path / "avaliacao.json").write_text(json.dumps(antigo), encoding="utf-8")
    (tmp_path / "previsoes_2024.csv").write_text("mandante\n", encoding="utf-8")
    with pytest.raises(ArtefatosAusentes, match="desatualizados.*uv run python scripts/treinar.py"):
        carregar_avaliacao(tmp_path)


def test_carregar_com_arquivo_faltando(tmp_path):
    df = calcular_features(carregar_partidas())[0]
    _, estado = calcular_features(carregar_partidas())
    salvar(avaliar(df), treinar_final(df), estado, ["Flamengo"], tmp_path)
    (tmp_path / "modelo_final.joblib").unlink()
    with pytest.raises(ArtefatosAusentes):
        carregar_simulador(tmp_path)
    carregar_avaliacao(tmp_path)
