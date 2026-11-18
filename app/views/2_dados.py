import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.controllers.eda_controller import (
    partidas_com_features,
    perfil_qualidade,
    resultados_por_temporada,
    vitoria_por_diff_elo,
    vitoria_por_forma,
)


@st.cache_data
def _partidas() -> pd.DataFrame:
    return partidas_com_features()


@st.cache_data
def _perfil() -> pd.DataFrame:
    return perfil_qualidade()


def _grafico_vitoria_por_faixa(tabela: pd.DataFrame, titulo: str, rotulo_x: str) -> go.Figure:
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


st.title("2. Entendimento dos dados")

st.header("Fonte")
st.write(
    "Kaggle `adaoduque/campeonato-brasileiro-de-futebol`, que cobre de 29/03/2003 a 08/12/2024. "
    "Esta é a única fonte de dados do projeto."
)
st.table(
    pd.DataFrame(
        {
            "Arquivo": [
                "campeonato-brasileiro-full.csv",
                "campeonato-brasileiro-gols.csv",
                "campeonato-brasileiro-cartoes.csv",
                "campeonato-brasileiro-estatisticas-full.csv",
            ],
            "Linhas": ["8.785", "9.861", "20.953", "17.570"],
            "Conteúdo": [
                "Jogos: data, rodada, times, placar, vencedor, arena, técnico, formação, estado",
                "Gols: partida, clube, atleta, minuto, tipo (pênalti / gol contra)",
                "Cartões: partida, clube, atleta, cartão, minuto",
                "Chutes, posse, passes, faltas e escanteios por time",
            ],
            "Cobertura": [
                "2003–2024",
                "2014–2024 (só descritivo)",
                "2014–2024 (só descritivo)",
                "Só cerca de 39% das linhas têm dados reais",
            ],
        }
    )
)

st.header("Qualidade dos dados")
st.write("Percentual de células vazias por coluna do arquivo de jogos.")
st.dataframe(
    _perfil(),
    hide_index=True,
    column_config={"pct_vazio": st.column_config.NumberColumn("% vazio", format="%.1f%%")},
)

st.header("Três descobertas na análise exploratória")
partidas = _partidas()

st.subheader("Jogar em casa vale quase metade das vitórias")
por_temporada = resultados_por_temporada(partidas).replace({"resultado": {"M": "Mandante", "E": "Empate", "V": "Visitante"}})
fig_a = px.bar(
    por_temporada,
    x="temporada",
    y="pct",
    color="resultado",
    category_orders={"resultado": ["Mandante", "Empate", "Visitante"]},
    labels={"temporada": "Temporada", "pct": "% dos jogos", "resultado": "Resultado"},
    title="Jogar em casa vale quase metade das vitórias",
)
st.plotly_chart(fig_a, use_container_width=True)
st.write(
    "Em todas as temporadas de 2003 a 2024 o mandante venceu entre 43,9% e 54,7% dos jogos, "
    "com média de 49,5%. O mando de campo é uma vantagem estável, por isso entra no modelo."
)

st.subheader("Quanto mais forte o mandante, mais ele vence")
fig_b = _grafico_vitoria_por_faixa(
    vitoria_por_diff_elo(partidas),
    "Quanto mais forte o mandante, mais ele vence: de 31% a 67%",
    "Diferença de Elo (mandante menos visitante)",
)
st.plotly_chart(fig_b, use_container_width=True)
st.write(
    "Entre as faixas com muitos jogos, a vitória do mandante sobe de 31% (Elo do visitante 100 a 200 pontos acima) "
    "para 67% (Elo do mandante 100 a 200 pontos acima). "
    "Cuidado com as pontas: as faixas extremas têm poucos jogos (de 0 a 14), então seus percentuais não são confiáveis."
)

st.subheader("Chegar em boa fase ajuda, mas pesa menos que a força do time")
fig_c = _grafico_vitoria_por_faixa(
    vitoria_por_forma(partidas),
    "Chegar em boa fase ajuda, mas pesa menos que a força do time",
    "Diferença de forma (pontos por jogo nos últimos 5 jogos, mandante menos visitante)",
)
st.plotly_chart(fig_c, use_container_width=True)
st.write(
    "A vitória do mandante vai de cerca de 45% (forma parecida) a cerca de 62% (mandante com forma bem melhor), "
    "uma subida mais suave que a da diferença de Elo. As faixas das pontas têm poucos jogos (45 e 72)."
)
