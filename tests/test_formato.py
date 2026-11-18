from app.controllers.formato import num, pct


def test_pct_usa_virgula_decimal():
    assert pct(0.48684) == "48,7%"
    assert pct(0.6066, 2) == "60,66%"
    assert pct(0.55, 0) == "55%"


def test_num_usa_virgula_decimal_e_sinal_opcional():
    assert num(1.0274, 3) == "1,027"
    assert num(-0.5, 2) == "-0,50"
    assert num(2.5, 1, sinal=True) == "+2,5"
    assert num(316.4, 0) == "316"


def test_frase_confiantes_verdadeira_nos_dois_casos():
    from app.controllers.formato import frase_confiantes

    assert "todos os 10 jogos" in frase_confiantes(10, 10) and "não é acerto extra" in frase_confiantes(10, 10)
    assert "7 dos 10 jogos" in frase_confiantes(10, 7) and "não é acerto extra" not in frase_confiantes(10, 7)
