import pytest
from streamlit.testing.v1 import AppTest

from app import config

PAGINAS = ["negocio", "dados", "preparacao", "modelagem", "avaliacao", "simulador"]


def _pagina(nome: str) -> AppTest:
    return AppTest.from_string(f"from app.views.{nome}_view import render\nrender()", default_timeout=60)


@pytest.fixture(autouse=True)
def cache_limpo():
    import streamlit as st

    st.cache_data.clear()


@pytest.mark.parametrize("pagina", PAGINAS)
def test_pagina_renderiza_sem_excecao(pagina):
    at = _pagina(pagina).run()
    assert not at.exception


def test_main_com_navegacao_renderiza():
    at = AppTest.from_file("app/main.py", default_timeout=60).run()
    assert not at.exception


@pytest.mark.parametrize("pagina", ["modelagem", "avaliacao", "simulador"])
def test_sem_artefatos_mostra_aviso(pagina, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    at = _pagina(pagina).run()
    assert not at.exception
    assert "uv run python scripts/treinar.py" in at.warning[0].value


def test_simulador_mesmo_time_mostra_erro():
    at = _pagina("simulador").run()
    at.selectbox[0].select("Flamengo")
    at.selectbox[1].select("Flamengo")
    at.run()
    assert "dois times diferentes" in at.error[0].value


def test_simulador_inverter_mando_muda_probabilidade():
    def p_mandante(casa, fora):
        at = _pagina("simulador").run()
        at.selectbox[0].select(casa)
        at.selectbox[1].select(fora)
        at.run()
        assert not at.exception
        return [m.value for m in at.metric if m.label == "Vitória do mandante"][0]

    assert p_mandante("Palmeiras", "Flamengo") != p_mandante("Flamengo", "Palmeiras")


def test_simulador_mostra_se_o_palpite_de_2024_bateu():
    at = _pagina("simulador").run()
    assert not at.exception
    assert "Palmeiras" in at.success[0].value and "acertou" in at.success[0].value


def test_simulador_mostra_palpite_e_evidencia_de_2024():
    at = _pagina("simulador").run()
    assert "Palpite do modelo: vitória do Palmeiras" in at.info[0].value
    assert any("acertou 181 e errou 199 dos 380 jogos" in m.value for m in at.markdown)


def test_avaliacao_mostra_graficos_expander_e_filtro_dos_jogos():
    at = _pagina("avaliacao").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 4  # 2 matrizes, acertos x erros, coeficientes
    assert len(at.expander) == 1 and len(at.radio) == 1
    assert len(at.expander[0].dataframe[0].value) == 380
    at.radio[0].set_value("Errou").run()
    assert len(at.expander[0].dataframe[0].value) == 199
    at.radio[0].set_value("Acertou").run()
    assert len(at.expander[0].dataframe[0].value) == 181
