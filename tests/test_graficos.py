import pandas as pd
import plotly.graph_objects as go

from app.views.componentes import graficos


def test_faixa_sem_jogos_nao_tem_barra_e_ganha_anotacao():
    tabela = pd.DataFrame(
        {"faixa": ["< 0", "0 a 1", "> 1"], "pct_vitoria_mandante": [float("nan"), 50.0, 75.0], "jogos": [0, 10, 4]}
    )
    fig = graficos.grafico_vitoria_por_faixa(tabela, "Titulo", "Eixo")
    assert isinstance(fig, go.Figure)
    assert pd.isna(fig.data[0].y[0]) and fig.data[0].y[1] == 50.0
    assert fig.data[0].text[0] == "" and "10 jogos" in fig.data[0].text[1]
    anotacoes = [(a.x, a.text) for a in fig.layout.annotations]
    assert anotacoes == [("< 0", "sem jogos")]


def test_graficos_devolvem_figuras():
    por_temporada = pd.DataFrame({"temporada": [2024] * 3, "resultado": ["Mandante", "Empate", "Visitante"], "pct": [50, 25, 25]})
    assert isinstance(graficos.grafico_resultados_por_temporada(por_temporada, "T"), go.Figure)
    assert isinstance(graficos.grafico_probabilidades(0.5, 0.3, 0.2), go.Figure)
    assert isinstance(graficos.grafico_matriz_confusao([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), go.Figure)
    coef = pd.DataFrame({"variável": ["a", "b"], "classe": ["Mandante", "Mandante"], "coeficiente": [0.1, -0.2]})
    assert isinstance(graficos.grafico_coeficientes(coef), go.Figure)


def test_grafico_acertos_erros_por_resultado():
    tabela = pd.DataFrame(
        {"resultado": ["Mandante", "Mandante", "Empate", "Empate"], "situação": ["Acertou", "Errou"] * 2, "jogos": [151, 29, 21, 80]}
    )
    fig = graficos.grafico_acertos_erros(tabela)
    assert isinstance(fig, go.Figure)
    assert {t.name for t in fig.data} == {"Acertou", "Errou"}
