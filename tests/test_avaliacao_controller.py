import pandas as pd
import pytest

from app import config
from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import dados_da_pagina, variavel_mais_forte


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
