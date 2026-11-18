from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"
PAGINAS = ["negocio", "dados", "preparacao", "modelagem", "avaliacao", "simulador"]


def _importa(arquivo: Path, *modulos: str) -> bool:
    texto = arquivo.read_text(encoding="utf-8")
    return any(f"import {m}" in texto or f"from {m}" in texto for m in modulos)


def test_views_nao_importam_models():
    for f in (APP / "views").rglob("*.py"):
        assert not _importa(f, "app.models", "app import models"), f


def test_deteccao_de_import_pega_as_formas_de_importar_models(tmp_path):
    for linha in ("from app import models", "import app.models", "from app.models import x"):
        arq = tmp_path / "v.py"
        arq.write_text(linha + "\n", encoding="utf-8")
        assert _importa(arq, "app.models", "app import models"), linha


def test_pasta_app_existe_independente_do_diretorio_atual():
    assert (APP / "main.py").is_file()


def test_models_e_controllers_nao_importam_streamlit_nem_plotly():
    for pasta in ("models", "controllers"):
        for f in (APP / pasta).rglob("*.py"):
            assert not _importa(f, "streamlit", "plotly"), f


def test_controllers_so_importam_models_config_e_o_formatador():
    for f in (APP / "controllers").glob("*.py"):
        texto = f.read_text(encoding="utf-8").replace("app.controllers.formato", "").replace("app.controllers import", "")
        assert "app.views" not in texto, f
        assert "app.controllers." not in texto or f.name == "__init__.py", f


@pytest.mark.parametrize("pagina", PAGINAS)
def test_cada_pagina_tem_controller_e_view(pagina):
    assert (APP / "controllers" / f"{pagina}_controller.py").is_file()
    assert (APP / "views" / f"{pagina}_view.py").is_file()
