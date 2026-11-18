import re

import pandas as pd
import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import dados_da_pagina, frase_empates, variavel_mais_forte
from app.controllers.formato import pct
from app.models.artefatos import carregar_avaliacao


def test_variavel_mais_forte_usa_maior_coeficiente_absoluto():
    coef = pd.DataFrame({"E": [0.1, -0.2], "M": [0.3, -0.9], "V": [-0.2, 0.4]}, index=["diff_elo", "forma"])
    assert variavel_mais_forte(coef) == ("forma", "M", -0.9)


def test_dados_da_pagina_identifica_diff_elo_como_mais_forte():
    d = dados_da_pagina()
    assert d.variavel_mais_forte == "diff_elo"
    assert "`diff_elo`" in d.texto_coeficientes and "{" not in d.texto_coeficientes


def test_dados_da_pagina_tabelas_prontas_para_exibir():
    d = dados_da_pagina()
    assert list(d.metricas.columns) == ["Modelo", "Acurácia", "Log-loss (menor é melhor)"]
    assert set(d.coeficientes.classe) == {"Empate", "Mandante", "Visitante"}
    assert len(d.matriz) == 3
    for texto in (d.texto_comparacao, d.texto_confianca, d.texto_limitacoes):
        assert "{" not in texto
    assert "Grêmio Barueri" in d.texto_limitacoes


def test_avaliacao_propaga_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    with pytest.raises(ArtefatosAusentes):
        dados_da_pagina()


def _textos(d):
    return [d.texto_comparacao, d.texto_confianca, d.texto_coeficientes, d.texto_limitacoes, d.ajuda_confianca]


def test_textos_em_ptbr_sem_ponto_decimal_nem_placeholder():
    d = dados_da_pagina()
    for texto in _textos(d) + [d.valor_confianca]:
        assert "{" not in texto and not re.search(r"\d\.\d", texto), texto


def test_confianca_nao_vende_acerto_do_modelo_e_mostra_a_regra_do_mandante():
    av = carregar_avaliacao(config.ARTEFATOS)
    d = dados_da_pagina()
    t = d.texto_confianca
    concordam = av["total_jogos"] - av["jogos_discordantes"]
    assert f"{concordam} de {av['total_jogos']}" in t
    assert f"{av['jogos_discordantes']} jogos" in t
    assert f"{av['acertos_modelo_discordantes']} contra {av['acertos_mandante_discordantes']}" in t
    assert pct(av["pct_mandante_vence_confiante"]) in t and pct(av["pct_mandante_vence_resto"]) in t
    assert "mesmo tanto" in t or pct(av["acuracia_mandante_confiante"]) in t
    assert d.valor_confianca == pct(av["pct_mandante_vence_confiante"])
    assert "Mandante vence" in d.rotulo_confianca and "Acurácia" not in d.rotulo_confianca


def test_comparacao_mostra_frequencias_e_explica_sorteio_sem_log_loss():
    av = carregar_avaliacao(config.ARTEFATOS)
    t = dados_da_pagina().texto_comparacao
    assert "calibrados" not in t
    for c in "MEV":
        assert pct(av["frequencias_treino"][c], 0) in t
    assert "Sorteio por frequência" in t and "não tem log-loss" in t


def test_coeficientes_comparam_diff_elo_com_as_demais_e_alertam_sobre_o_sinal():
    av = carregar_avaliacao(config.ARTEFATOS)
    coef = av["coeficientes"].abs()
    x, y = coef.loc["diff_elo"].max(), coef.drop("diff_elo").max().max()
    t = dados_da_pagina().texto_coeficientes
    assert f"{x:.2f}".replace(".", ",") in t and f"{y:.2f}".replace(".", ",") in t
    assert f"{x / y:.0f}×" in t
    assert "pelo sinal" in t
    # o exemplo do texto (forma_mandante negativo para Mandante) precisa ser verdade nos dados
    assert av["coeficientes"].loc["forma_mandante", "M"] < 0 and "negativo" in t


def test_limitacoes_usam_empates_previstos_e_elo_inicial_calculados():
    t = dados_da_pagina().texto_limitacoes
    assert "não previu nenhum empate em 2024 (0 de 380)" in t
    assert "recomeça em 1500" in t and "zero" not in t


def test_frase_empates_funciona_com_numero_diferente_de_zero():
    assert frase_empates(0, 380) == "não previu nenhum empate em 2024 (0 de 380)"
    assert frase_empates(1, 380) == "previu só 1 empate em 2024 (1 de 380)"
    assert frase_empates(5, 380) == "previu só 5 empates em 2024 (5 de 380)"


def test_afirmacao_do_mesmo_tanto_vale_nos_dados_atuais():
    # os textos dizem que, nos jogos confiantes, modelo e regra do mandante acertam o mesmo tanto
    av = carregar_avaliacao(config.ARTEFATOS)
    assert av["acuracia_confiante"] == av["acuracia_mandante_confiante"]
