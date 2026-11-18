from app.controllers import negocio_controller, preparacao_controller


def test_negocio_traz_os_quatro_textos():
    d = negocio_controller.dados_da_pagina()
    assert "simulador de confrontos" in d.contexto
    assert d.beneficiados and d.pergunta.startswith("Usando apenas") and d.limites.startswith("- ")


def test_preparacao_traz_tabela_e_regra_de_vazamento():
    d = preparacao_controller.dados_da_pagina()
    assert list(d.problemas.columns) == ["Problema", "Tratamento"]
    assert len(d.problemas) == 10
    renomeacao = d.problemas[d.problemas.Problema.str.contains("Barueri")].iloc[0]
    assert "distintos" in renomeacao.Tratamento
    assert "jogos anteriores" in d.regra_vazamento


def test_preparacao_item_dos_nomes_de_times():
    d = preparacao_controller.dados_da_pagina()
    nomes = d.problemas[d.problemas.Problema.str.startswith("45 nomes")].iloc[0]
    assert "sem grafias diferentes para o mesmo nome" in nomes.Tratamento
    assert "única ressalva é um clube renomeado (próximo item)" in nomes.Tratamento
