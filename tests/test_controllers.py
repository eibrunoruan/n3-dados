import numpy as np
import pandas as pd
import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import obter_avaliacao
from app.controllers.eda_controller import (
    partidas_com_features,
    perfil_qualidade,
    resultados_por_temporada,
    vitoria_por_diff_elo,
    vitoria_por_forma,
)
from app.controllers.simulador_controller import Previsao, prever_confronto, times_disponiveis


def test_resultados_por_temporada_somam_100():
    r = resultados_por_temporada(partidas_com_features())
    assert np.allclose(r.groupby("temporada").pct.sum(), 100)


def test_faixas_elo_cobrem_todos_os_jogos():
    df = partidas_com_features()
    r = vitoria_por_diff_elo(df)
    assert r.jogos.sum() == (df.temporada >= 2006).sum() and len(r) == 8
    assert r.faixa.iloc[0] == "< -300" and r.faixa.iloc[-1] == "> 300"
    assert r.pct_vitoria_mandante.dropna().between(0, 100).all()
    assert r.pct_vitoria_mandante[r.jogos == 0].isna().all()


def test_vitoria_mandante_cresce_com_diff_elo():
    r = vitoria_por_diff_elo(partidas_com_features())
    populadas = r[r.jogos > 0].set_index("faixa").pct_vitoria_mandante
    assert populadas["100 a 200"] > populadas["0 a 100"] > populadas["-100 a 0"] > populadas["-200 a -100"]


def test_faixas_forma_cobrem_todos_os_jogos():
    df = partidas_com_features()
    r = vitoria_por_forma(df)
    assert r.jogos.sum() == (df.temporada >= 2006).sum() and len(r) == 10
    assert r.faixa.iloc[0] == "< -2" and r.faixa.iloc[-1] == "> 2"


def test_faixas_respeitam_limite_inferior_inclusivo():
    df = pd.DataFrame(
        {
            "temporada": [2010, 2010, 2010],
            "resultado": ["M", "E", "V"],
            "diff_elo": [-300.0, 0.0, 300.0],
            "forma_mandante": [0.0, 1.0, 3.0],
            "forma_visitante": [2.0, 1.0, 1.0],
        }
    )
    elo = vitoria_por_diff_elo(df).set_index("faixa").jogos
    assert elo["-300 a -200"] == 1 and elo["0 a 100"] == 1 and elo["> 300"] == 1
    forma = vitoria_por_forma(df).set_index("faixa").jogos
    assert forma["-2,0 a -1,5"] == 1 and forma["0,0 a 0,5"] == 1 and forma["> 2"] == 1


def test_perfil_qualidade_formacao():
    p = perfil_qualidade().set_index("coluna")
    assert p.loc["formacao_mandante", "pct_vazio"] == pytest.approx(4975 / 8785 * 100, abs=0.1)
    assert p.loc["arena", "pct_vazio"] == 0


def test_prever_confronto_probabilidades():
    p = prever_confronto("Palmeiras", "Flamengo")
    assert isinstance(p, Previsao)
    assert p.p_mandante + p.p_empate + p.p_visitante == pytest.approx(1)


def test_prever_mesmo_time_erro():
    with pytest.raises(ValueError, match="dois times diferentes"):
        prever_confronto("Flamengo", "Flamengo")


def test_prever_time_desconhecido_erro():
    with pytest.raises(ValueError, match="Inexistente"):
        prever_confronto("Inexistente", "Flamengo")


def test_times_disponiveis_sao_os_20_de_2024():
    assert len(times_disponiveis()) == 20 and "Vitoria" in times_disponiveis()


def test_controllers_propagam_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    with pytest.raises(ArtefatosAusentes):
        obter_avaliacao()
    with pytest.raises(ArtefatosAusentes):
        times_disponiveis()
    with pytest.raises(ArtefatosAusentes):
        prever_confronto("Palmeiras", "Flamengo")


def test_parametros_modelo_expoe_constantes_do_modelo():
    from app.controllers.avaliacao_controller import parametros_modelo
    from app.models import features, preditor

    p = parametros_modelo()
    assert p["K"] == features.K and p["VANTAGEM_MANDO"] == features.VANTAGEM_MANDO
    assert p["FEATURES"] == features.FEATURES
    assert p["TEMPORADA_TESTE"] == preditor.TEMPORADA_TESTE
    assert p["LIMIAR_CONFIANCA"] == preditor.LIMIAR_CONFIANCA
