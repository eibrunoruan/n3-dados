import numpy as np
import pandas as pd
import pytest

from app.controllers.dados_controller import (
    dados_da_pagina,
    partidas_com_features,
    perfil_qualidade,
    resultados_por_temporada,
    vitoria_por_diff_elo,
    vitoria_forma_parecida,
    vitoria_por_forma,
)


def test_resultados_por_temporada_somam_100():
    r = resultados_por_temporada(partidas_com_features())
    assert np.allclose(r.groupby("temporada").pct.sum(), 100)


def test_faixas_elo_cobrem_todos_os_jogos():
    df = partidas_com_features()
    r = vitoria_por_diff_elo(df)
    assert r.jogos.sum() == (df.temporada >= 2006).sum() and len(r) == 8
    assert r.faixa.iloc[0] == "< -300" and r.faixa.iloc[-1] == "≥ 300"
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
    assert r.faixa.iloc[0] == "< -2" and r.faixa.iloc[-1] == "≥ 2"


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
    assert elo["-300 a -200"] == 1 and elo["0 a 100"] == 1 and elo["≥ 300"] == 1
    forma = vitoria_por_forma(df).set_index("faixa").jogos
    assert forma["-2,0 a -1,5"] == 1 and forma["0,0 a 0,5"] == 1 and forma["≥ 2"] == 1


def test_perfil_qualidade_formacao():
    p = perfil_qualidade().set_index("coluna")
    assert p.loc["formacao_mandante", "pct_vazio"] == pytest.approx(4975 / 8785 * 100, abs=0.1)
    assert p.loc["arena", "pct_vazio"] == 0


def test_numeros_da_eda_sao_calculados_e_entram_nos_textos():
    d = dados_da_pagina()
    assert "43,9" in d.resultados.texto and "54,7" in d.resultados.texto and "49,5" in d.resultados.texto
    assert "{" not in d.resultados.texto + d.elo.texto + d.forma.texto
    assert d.elo.titulo_grafico == "Quanto mais forte o mandante, mais ele vence: de 31% a 67%"
    assert "sobe de 31%" in d.elo.texto and "para 67%" in d.elo.texto and "de 0 a 14" in d.elo.texto
    df = partidas_com_features()
    pct_parecida, _ = vitoria_forma_parecida(df)
    assert f"cerca de {pct_parecida:.0f}%" in d.forma.texto and "cerca de 62%" in d.forma.texto and "(45 e 72)" in d.forma.texto
    assert "|diferença de forma| < 0,5" in d.forma.texto


def test_numeros_da_eda_acompanham_os_dados():
    d = dados_da_pagina()
    m = d.resultados.tabela[d.resultados.tabela.resultado == "Mandante"].pct
    assert f"{m.min():.1f}".replace(".", ",") in d.resultados.texto
    elo = d.elo.tabela.set_index("faixa").pct_vitoria_mandante
    assert f"{elo['-200 a -100']:.0f}%" in d.elo.titulo_grafico


def test_dados_da_pagina_tabelas_prontas_para_exibir():
    d = dados_da_pagina()
    assert set(d.resultados.tabela.resultado) == {"Mandante", "Empate", "Visitante"}
    assert list(d.arquivos.columns) == ["Arquivo", "Linhas", "Conteúdo", "Cobertura"]
    assert list(d.perfil.columns) == ["coluna", "pct_vazio"]
    assert d.fonte.startswith("Kaggle")


def test_faixas_arredondam_ruido_de_ponto_flutuante():
    # 0.7 - 0.2 = 0.49999999999999994: sem arredondar cairia na faixa errada
    df = pd.DataFrame(
        {
            "temporada": [2010],
            "resultado": ["M"],
            "diff_elo": [0.0],
            "forma_mandante": [0.7],
            "forma_visitante": [0.2],
        }
    )
    assert 0.7 - 0.2 < 0.5
    forma = vitoria_por_forma(df).set_index("faixa").jogos
    assert forma["0,5 a 1,0"] == 1 and forma["0,0 a 0,5"] == 0


def test_forma_parecida_e_calculada_direto_pela_diferenca_absoluta():
    df = pd.DataFrame(
        {
            "temporada": [2010] * 5,
            "resultado": ["M", "V", "M", "M", "V"],
            "diff_elo": [0.0] * 5,
            "forma_mandante": [1.0, 1.2, 2.0, 0.7, 3.0],
            "forma_visitante": [1.0, 1.5, 1.0, 0.2, 0.0],
        }
    )
    # |dif| = 0, 0.3, 1.0, 0.5 (fora, pois 0.5 não é < 0.5), 3.0 -> só os 2 primeiros: M e V
    pct, jogos = vitoria_forma_parecida(df)
    assert jogos == 2 and pct == pytest.approx(50.0)


def test_forma_parecida_ignora_temporadas_de_aquecimento():
    df = pd.DataFrame(
        {
            "temporada": [2004, 2010],
            "resultado": ["V", "M"],
            "diff_elo": [0.0, 0.0],
            "forma_mandante": [1.0, 1.0],
            "forma_visitante": [1.0, 1.0],
        }
    )
    assert vitoria_forma_parecida(df) == (100.0, 1)


def test_titulo_do_grafico_de_resultados_e_o_novo():
    assert dados_da_pagina().resultados.titulo_grafico == "O mandante vence quase metade dos jogos"
