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
