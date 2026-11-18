from pathlib import Path

import pytest

APP = Path("app")
PAGINAS = ["negocio", "dados", "preparacao", "modelagem", "avaliacao", "simulador"]


def _importa(arquivo: Path, *modulos: str) -> bool:
    texto = arquivo.read_text(encoding="utf-8")
    return any(f"import {m}" in texto or f"from {m}" in texto for m in modulos)


def test_views_nao_importam_models():
    for f in (APP / "views").rglob("*.py"):
        assert not _importa(f, "app.models"), f


def test_models_e_controllers_nao_importam_streamlit_nem_plotly():
    for pasta in ("models", "controllers"):
        for f in (APP / pasta).rglob("*.py"):
            assert not _importa(f, "streamlit", "plotly"), f


def test_controllers_so_importam_models_e_config():
    for f in (APP / "controllers").glob("*.py"):
        assert not _importa(f, "app.views", "app.controllers.") or f.name == "__init__.py", f


@pytest.mark.parametrize("pagina", PAGINAS)
def test_cada_pagina_tem_controller_e_view(pagina):
    assert (APP / "controllers" / f"{pagina}_controller.py").is_file()
    assert (APP / "views" / f"{pagina}_view.py").is_file()
