import pytest

from app import config
from app.models.conteudo import ler_conteudo


def test_ler_conteudo_sem_valores_devolve_texto_sem_formatar(tmp_path, monkeypatch):
    (tmp_path / "app" / "conteudo").mkdir(parents=True)
    (tmp_path / "app" / "conteudo" / "x.md").write_text("Olá {literal}\n", encoding="utf-8")
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    assert ler_conteudo("x") == "Olá {literal}"


def test_ler_conteudo_preenche_placeholders(tmp_path, monkeypatch):
    (tmp_path / "app" / "conteudo").mkdir(parents=True)
    (tmp_path / "app" / "conteudo" / "x.md").write_text("K = {k:.0f} e {taxa:.0%}\n", encoding="utf-8")
    monkeypatch.setattr(config, "RAIZ", tmp_path)
    assert ler_conteudo("x", k=20.0, taxa=1 / 3) == "K = 20 e 33%"


def test_ler_conteudo_inexistente_da_erro():
    with pytest.raises(FileNotFoundError):
        ler_conteudo("nao_existe")
