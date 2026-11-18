from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import config

PAGINAS = ["1_negocio", "2_dados", "3_preparacao", "4_modelagem", "5_avaliacao", "6_simulador"]


@pytest.fixture(autouse=True)
def cache_limpo():
    import streamlit as st

    st.cache_data.clear()


@pytest.mark.parametrize("pagina", PAGINAS)
def test_pagina_renderiza_sem_excecao(pagina):
    at = AppTest.from_file(f"app/views/{pagina}.py", default_timeout=60).run()
    assert not at.exception


def test_main_com_navegacao_renderiza():
    at = AppTest.from_file("app/main.py", default_timeout=60).run()
    assert not at.exception


@pytest.mark.parametrize("pagina", ["5_avaliacao", "6_simulador"])
def test_sem_artefatos_mostra_aviso(pagina, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTEFATOS", tmp_path)
    at = AppTest.from_file(f"app/views/{pagina}.py", default_timeout=60).run()
    assert not at.exception
    assert "uv run python scripts/treinar.py" in at.warning[0].value


def test_simulador_mesmo_time_mostra_erro():
    at = AppTest.from_file("app/views/6_simulador.py", default_timeout=60).run()
    at.selectbox[0].select("Flamengo")
    at.selectbox[1].select("Flamengo")
    at.run()
    assert "dois times diferentes" in at.error[0].value


def test_simulador_inverter_mando_muda_probabilidade():
    def p_mandante(casa, fora):
        at = AppTest.from_file("app/views/6_simulador.py", default_timeout=60).run()
        at.selectbox[0].select(casa)
        at.selectbox[1].select(fora)
        at.run()
        assert not at.exception
        return [m.value for m in at.metric if m.label == "Vitória do mandante"][0]

    assert p_mandante("Palmeiras", "Flamengo") != p_mandante("Flamengo", "Palmeiras")


def test_views_nao_importam_models():
    for f in Path("app/views").glob("*.py"):
        assert "app.models" not in f.read_text()
