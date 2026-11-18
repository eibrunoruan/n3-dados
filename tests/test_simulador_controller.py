import re

import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.formato import pct
from app.models.artefatos import carregar_avaliacao
from app.controllers.simulador_controller import (
    Previsao,
    conferir_jogo_2024,
    dados_da_pagina,
    prever_confronto,
    times_disponiveis,
)
from app.models.repositorio import carregar_partidas


def test_prever_confronto_probabilidades():
    p = prever_confronto("Palmeiras", "Flamengo")
    assert isinstance(p, Previsao)
    assert p.p_mandante + p.p_empate + p.p_visitante == pytest.approx(1)
    assert "Palmeiras" in p.texto_porque and "Flamengo" in p.texto_porque and "{" not in p.texto_porque


def test_previsao_traz_palpite_com_regra_de_empate():
    limiar = carregar_avaliacao(config.ARTEFATOS)["limiar_empate"]
    assert limiar == 0.295
    for casa, fora in [("Palmeiras", "Flamengo"), ("Flamengo", "Palmeiras"), ("Fortaleza", "Vitoria")]:
        p = prever_confronto(casa, fora)
        lado = f"vitória do {casa}" if p.p_mandante >= p.p_visitante else f"vitória do {fora}"
        assert p.palpite == ("empate" if p.p_empate >= limiar else lado)
    assert prever_confronto("Palmeiras", "Flamengo").palpite == "vitória do Palmeiras"  # p_E do modelo final é 28,7% < 29,5%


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
    assert "quando" in r and "exatamente o mesmo" in r and "o palpite foi mandante em todos os 122 jogos" in r
    m = d.texto_modelo
    assert "2006–2024" in m and "1500" in m and "ao fim de 2024" in m and "{" not in m
    assert "29,5%" in m and "2021–2023" in m
    assert d.texto_evidencia == "Em 2024 o palpite do modelo acertou 181 e errou 199 dos 380 jogos."


def test_porque_distingue_intercepto_de_vantagem_do_elo():
    t = prever_confronto("Palmeiras", "Flamengo").texto_porque
    assert "intercepto" in t and "60 pontos" in t and "{" not in t
    assert not re.search(r"\d\.\d", t)


def test_simulador_palmeiras_flamengo_e_inverso_nao_mudam():
    assert f"{prever_confronto('Palmeiras', 'Flamengo').p_mandante:.1%}" == "49.5%"
    assert f"{prever_confronto('Flamengo', 'Palmeiras').p_mandante:.1%}" == "45.3%"


def test_conferir_jogo_2024_compara_palpite_com_resultado_real():
    c = conferir_jogo_2024("Palmeiras", "Flamengo")
    previsoes = carregar_avaliacao(config.ARTEFATOS)["previsoes"]
    jogo = previsoes[(previsoes.mandante == "Palmeiras") & (previsoes.visitante == "Flamengo")].iloc[0]
    partidas = carregar_partidas()
    real = partidas[(partidas.mandante == "Palmeiras") & (partidas.visitante == "Flamengo") & (partidas.temporada == 2024)].iloc[0]
    assert c.acertou == (jogo.previsto == jogo.resultado)
    assert c.acertou is True and jogo.previsto == "E"  # 0 x 0, e p_E 29,9% >= limiar 29,5%
    t = c.texto
    assert f"{real.gols_mandante} x {real.gols_visitante}" in t and "21/04/2024" in t
    assert "empate" in t and "vitória do Palmeiras" in t and pct(jogo.p_M) in t
    assert "O palpite era empate" in t and "palpite acima vêm do modelo final (2006–2024)" in t
    assert "até 2023" in t and "acertou" in t and "O palpite era empate" in t
    assert "{" not in t and not re.search(r"\d\.\d", t)


def test_conferir_jogo_2024_acerto_e_mesmo_time():
    previsoes = carregar_avaliacao(config.ARTEFATOS)["previsoes"]
    acerto = previsoes[previsoes.previsto == previsoes.resultado].iloc[0]
    c = conferir_jogo_2024(acerto.mandante, acerto.visitante)
    assert c.acertou is True and "acertou" in c.texto
    with pytest.raises(ValueError, match="dois times diferentes"):
        conferir_jogo_2024("Flamengo", "Flamengo")


def test_simulador_propaga_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    for chamada in (
        dados_da_pagina,
        times_disponiveis,
        lambda: prever_confronto("Palmeiras", "Flamengo"),
        lambda: conferir_jogo_2024("Palmeiras", "Flamengo"),
    ):
        with pytest.raises(ArtefatosAusentes):
            chamada()
