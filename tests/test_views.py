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


@pytest.mark.parametrize("pagina", ["avaliacao", "simulador"])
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
    assert "Palmeiras" in at.warning[0].value and "errou" in at.warning[0].value
