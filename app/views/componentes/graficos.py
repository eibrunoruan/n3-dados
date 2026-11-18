import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_CLASSES = ["Empate", "Mandante", "Visitante"]


def grafico_resultados_por_temporada(tabela: pd.DataFrame, titulo: str) -> go.Figure:
    return px.bar(
        tabela,
        x="temporada",
        y="pct",
        color="resultado",
        category_orders={"resultado": ["Mandante", "Empate", "Visitante"]},
        labels={"temporada": "Temporada", "pct": "% dos jogos", "resultado": "Resultado"},
        title=titulo,
    )


def grafico_vitoria_por_faixa(tabela: pd.DataFrame, titulo: str, rotulo_x: str) -> go.Figure:
    # Faixa sem jogos vem como NaN: a barra não é desenhada e a faixa é anotada como "sem jogos".
    fig = go.Figure(
        go.Bar(
            x=tabela.faixa,
            y=tabela.pct_vitoria_mandante,
            customdata=tabela.jogos,
            text=[f"{p:.0f}%<br>({j} jogos)" if j else "" for p, j in zip(tabela.pct_vitoria_mandante, tabela.jogos)],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f}% de vitórias do mandante<br>%{customdata} jogos<extra></extra>",
        )
    )
    for faixa in tabela.faixa[tabela.jogos == 0]:
        fig.add_annotation(x=faixa, y=2, text="sem jogos", showarrow=False)
    fig.update_layout(
        title=titulo,
        xaxis_title=rotulo_x,
        yaxis_title="% de vitórias do mandante",
        yaxis_range=[0, 115],
    )
    return fig


def grafico_matriz_confusao(matriz: list[list[int]]) -> go.Figure:
    return px.imshow(
        matriz,
        x=_CLASSES,
        y=_CLASSES,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Previsto", "y": "Real", "color": "Jogos"},
    )


def grafico_acertos_erros(tabela: pd.DataFrame) -> go.Figure:
    return px.bar(
        tabela,
        x="resultado",
        y="jogos",
        color="situação",
        barmode="group",
        text_auto=True,
        category_orders={"resultado": ["Mandante", "Empate", "Visitante"], "situação": ["Acertou", "Errou"]},
        labels={"resultado": "Resultado real", "jogos": "Jogos", "situação": "Palpite"},
        color_discrete_map={"Acertou": "#2ca02c", "Errou": "#d62728"},
    )


def grafico_coeficientes(coeficientes: pd.DataFrame) -> go.Figure:
    return px.bar(
        coeficientes,
        x="variável",
        y="coeficiente",
        color="classe",
        barmode="group",
        title="Coeficientes da regressão logística (variáveis padronizadas)",
    )


def grafico_probabilidades(p_mandante: float, p_empate: float, p_visitante: float) -> go.Figure:
    rotulos = [("Mandante", p_mandante), ("Empate", p_empate), ("Visitante", p_visitante)]
    fig = go.Figure(
        go.Bar(
            y=["Probabilidade"] * 3,
            x=[p for _, p in rotulos],
            orientation="h",
            text=[f"{nome} {p:.0%}" for nome, p in rotulos],
            marker_color=["#1f77b4", "#9e9e9e", "#d62728"],
        )
    )
    fig.update_layout(barmode="stack", xaxis_tickformat=".0%", xaxis_range=[0, 1], height=180, showlegend=False,
                      margin=dict(t=10, b=10))
    return fig
