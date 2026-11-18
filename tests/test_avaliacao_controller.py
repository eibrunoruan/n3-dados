import re

import pandas as pd
import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import dados_da_pagina, frase_empates, jogos_2024, variavel_mais_forte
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
    assert list(d.metricas.columns) == ["Modelo", "Acurácia", "Acertos", "Erros", "Log-loss (menor é melhor)"]
    assert len(d.metricas) == 5
    assert set(d.coeficientes.classe) == {"Empate", "Mandante", "Visitante"}
    assert len(d.matriz) == 3
    for texto in (d.texto_comparacao, d.texto_confianca, d.texto_limitacoes, d.texto_empates):
        assert "{" not in texto
    assert "Grêmio Barueri" in d.texto_limitacoes


def test_avaliacao_propaga_artefatos_ausentes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    with pytest.raises(ArtefatosAusentes):
        dados_da_pagina()


def _textos(d):
    return [d.texto_comparacao, d.texto_confianca, d.texto_coeficientes, d.texto_limitacoes, d.ajuda_confianca, d.texto_empates, d.resumo_acertos]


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
    assert pct(av["acuracia_mandante_confiante"]) in t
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
    assert "previu 68 empates em 2024 (68 de 380) e acertou só 21" in t
    assert "recomeça em 1500" in t and "zero" not in t


def test_frase_empates_funciona_com_numeros_diferentes():
    assert frase_empates(0, 0, 380) == "não previu nenhum empate em 2024 (0 de 380)"
    assert frase_empates(1, 1, 380) == "previu 1 empate em 2024 (1 de 380) e acertou só 1"
    assert frase_empates(5, 2, 380) == "previu 5 empates em 2024 (5 de 380) e acertou só 2"


def test_afirmacao_sobre_jogos_confiantes_e_calculada_e_vale_nos_dados_atuais():
    av = carregar_avaliacao(config.ARTEFATOS)
    assert av["jogos_confiantes"] == av["confiantes_palpite_mandante"] == 122
    assert av["acuracia_confiante"] == av["acuracia_mandante_confiante"]
    d = dados_da_pagina()
    assert "o palpite foi mandante em todos os 122 jogos" in d.texto_confianca
    assert "exatamente o mesmo" in d.texto_confianca and "mesmo tanto" not in d.texto_confianca


def test_resumo_de_acertos_e_erros_bate_com_os_artefatos():
    d = dados_da_pagina()
    assert d.resumo_acertos == "Em 2024 o palpite do modelo acertou 181 e errou 199 dos 380 jogos."
    t = d.acertos_por_resultado
    assert list(t.columns) == ["resultado", "situação", "jogos"]
    assert t.groupby("situação").jogos.sum().to_dict() == {"Acertou": 181, "Errou": 199}
    assert set(t.resultado) == {"Mandante", "Empate", "Visitante"}


def test_texto_dos_empates_e_calculado_e_honesto():
    av = carregar_avaliacao(config.ARTEFATOS)
    t = dados_da_pagina().texto_empates
    p_max = av["previsoes"].p_E.max()
    assert f"{p_max:.3f}".replace(".", ",") in t or pct(p_max) in t
    assert "29,5%" in t and "2021" in t and "2023" in t
    assert "previu 68 empates e acertou 21" in t
    assert "de 185 para 181" in t and "180" in t
    assert "visitante" in t and "{" not in t


def test_jogos_2024_filtra_por_acerto():
    todos, acertou, errou = jogos_2024("Todos"), jogos_2024("Acertou"), jogos_2024("Errou")
    assert (len(todos), len(acertou), len(errou)) == (380, 181, 199)
    assert list(todos.columns) == ["Data", "Jogo", "Placar", "Resultado", "Palpite", "Acertou?"]
    assert set(acertou["Acertou?"]) == {"✅"} and set(errou["Acertou?"]) == {"❌"}
    linha = todos[todos.Jogo == "Palmeiras x Flamengo"].iloc[0]
    assert (linha.Data, linha.Placar, linha.Resultado, linha.Palpite, linha["Acertou?"]) == ("21/04/2024", "0 x 0", "Empate", "Empate", "✅")
    datas = pd.to_datetime(todos.Data, format="%d/%m/%Y")
    assert datas.is_monotonic_increasing


def test_jogos_2024_filtro_invalido():
    with pytest.raises(ValueError):
        jogos_2024("Qualquer")
