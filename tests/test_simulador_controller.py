import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.simulador_controller import Previsao, dados_da_pagina, prever_confronto, times_disponiveis


def test_prever_confronto_probabilidades():
    p = prever_confronto("Palmeiras", "Flamengo")
    assert isinstance(p, Previsao)
    assert p.p_mandante + p.p_empate + p.p_visitante == pytest.approx(1)
    assert "Palmeiras" in p.texto_porque and "Flamengo" in p.texto_porque and "{" not in p.texto_porque


def test_prever_mesmo_time_erro():
    with pytest.raises(ValueError, match="dois times diferentes"):
        prever_confronto("Flamengo", "Flamengo")


def test_prever_time_desconhecido_erro():
    with pytest.raises(ValueError, match="Inexistente"):
        prever_confronto("Inexistente", "Flamengo")


def test_times_disponiveis_sao_os_20_de_2024():
    assert len(times_disponiveis()) == 20 and "Vitoria" in times_disponiveis()


def test_dados_da_pagina_traz_times_padrao_e_recomendacao():
    d = dados_da_pagina()
    assert d.times == times_disponiveis()
    assert d.times[d.indice_mandante] == "Palmeiras" and d.times[d.indice_visitante] == "Flamengo"
    assert "{" not in d.texto_recomendacao and "%" in d.texto_recomendacao


def test_simulador_propaga_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    for chamada in (dados_da_pagina, times_disponiveis, lambda: prever_confronto("Palmeiras", "Flamengo")):
        with pytest.raises(ArtefatosAusentes):
            chamada()
