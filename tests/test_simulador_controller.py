import re

import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.formato import pct
from app.models.artefatos import carregar_avaliacao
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


def test_textos_do_simulador_calculados_e_honestos():
    d = dados_da_pagina()
    av = carregar_avaliacao(config.ARTEFATOS)
    r = d.texto_recomendacao
    assert "{" not in r and not re.search(r"\d\.\d", r)
    assert pct(av["pct_mandante_vence_confiante"]) in r and pct(av["pct_mandante_vence_resto"]) in r
    assert "quando" in r and "mesmo tanto" in r
    m = d.texto_modelo
    assert "2006–2024" in m and "1500" in m and "ao fim de 2024" in m and "{" not in m


def test_porque_distingue_intercepto_de_vantagem_do_elo():
    t = prever_confronto("Palmeiras", "Flamengo").texto_porque
    assert "intercepto" in t and "60 pontos" in t and "{" not in t
    assert not re.search(r"\d\.\d", t)


def test_simulador_palmeiras_flamengo_e_inverso_nao_mudam():
    assert f"{prever_confronto('Palmeiras', 'Flamengo').p_mandante:.1%}" == "49.5%"
    assert f"{prever_confronto('Flamengo', 'Palmeiras').p_mandante:.1%}" == "45.3%"


def test_simulador_propaga_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    for chamada in (dados_da_pagina, times_disponiveis, lambda: prever_confronto("Palmeiras", "Flamengo")):
        with pytest.raises(ArtefatosAusentes):
            chamada()
