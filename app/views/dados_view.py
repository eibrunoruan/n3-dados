import streamlit as st

from app.controllers.dados_controller import DadosDados, Descoberta, dados_da_pagina
from app.views.componentes import graficos


@st.cache_data
def _dados() -> DadosDados:
    return dados_da_pagina()


def _descoberta(d: Descoberta, figura) -> None:
    st.subheader(d.subtitulo)
    st.plotly_chart(figura, use_container_width=True)
    st.write(d.texto)


def render() -> None:
    dados = _dados()
    st.title("2. Entendimento dos dados")

    st.header("Fonte")
    st.write(dados.fonte)
    st.table(dados.arquivos)

    st.header("Qualidade dos dados")
    st.write("Percentual de células vazias por coluna do arquivo de jogos.")
    st.dataframe(
        dados.perfil,
        hide_index=True,
        column_config={"coluna": "Coluna", "pct_vazio": st.column_config.NumberColumn("% vazio", format="%.1f%%")},
    )

    st.header("Três descobertas na análise exploratória")
    r, e, f = dados.resultados, dados.elo, dados.forma
    _descoberta(r, graficos.grafico_resultados_por_temporada(r.tabela, r.titulo_grafico))
    _descoberta(e, graficos.grafico_vitoria_por_faixa(
        e.tabela, e.titulo_grafico, "Diferença de Elo (mandante menos visitante)"))
    _descoberta(f, graficos.grafico_vitoria_por_faixa(
        f.tabela, f.titulo_grafico,
        "Diferença de forma (pontos por jogo nos últimos 5 jogos, mandante menos visitante)"))
