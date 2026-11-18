from app.controllers.modelagem_controller import dados_da_pagina
from app.models import features, preditor


def test_textos_usam_as_constantes_do_modelo():
    d = dados_da_pagina()
    assert f"K = {features.K:.0f}" in d.parametros_elo
    assert f"`mando = {features.VANTAGEM_MANDO:.0f}`" in d.parametros_elo
    assert str(preditor.TEMPORADA_TESTE) in d.treino_teste
    assert f"{features.JANELA_FORMA} jogos" in d.variaveis
    assert "1,37" in d.legenda_variaveis
    for texto in (d.tipo_tarefa, d.intro_elo, d.parametros_elo, d.variaveis, d.treino_teste):
        assert "{" not in texto


def test_variaveis_listam_todas_as_features():
    d = dados_da_pagina()
    for f in features.FEATURES:
        assert f"`{f}`" in d.variaveis


def test_regra_de_empate_explica_limiar_e_validacao():
    d = dados_da_pagina()
    t = d.regra_empate
    assert "29,5%" in t and "2021" in t and "2023" in t and "{" not in t
    assert "acertou 47,98% dos 1140 jogos contra 47,72% sem ela (3 jogos de diferença)" in t
