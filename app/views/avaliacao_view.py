import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import FILTROS_JOGOS, dados_da_pagina, jogos_2024
from app.views.componentes import graficos


def render() -> None:
    st.title("5. Avaliação")

    try:
        dados = dados_da_pagina()
    except ArtefatosAusentes:
        st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
        st.stop()

    st.header("Comparação com as referências (temporada 2024)")
    st.dataframe(
        dados.metricas,
        hide_index=True,
        column_config={
            "Acurácia": st.column_config.NumberColumn(format="percent"),
            "Acertos": st.column_config.NumberColumn(format="%d"),
            "Erros": st.column_config.NumberColumn(format="%d"),
            "Log-loss (menor é melhor)": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.write(dados.texto_comparacao)

    st.header("O palpite com e sem regra de empate")
    st.write(dados.texto_empates)

    st.header("Acertos e erros em 2024")
    st.write(dados.resumo_acertos)
    st.plotly_chart(graficos.grafico_acertos_erros(dados.acertos_por_resultado), use_container_width=True)
    with st.expander("Ver os 380 jogos de 2024"):
        filtro = st.radio("Mostrar", FILTROS_JOGOS, horizontal=True)
        st.dataframe(jogos_2024(filtro), hide_index=True)

    st.header("Quando o modelo está confiante")
    st.metric(dados.rotulo_confianca, dados.valor_confianca, help=dados.ajuda_confianca)
    st.write(dados.texto_confianca)

    st.header("Matriz de confusão (linhas: resultado real; colunas: palpite)")
    com_regra, sem_regra = st.columns(2)
    com_regra.subheader("Com regra de empate")
    com_regra.plotly_chart(graficos.grafico_matriz_confusao(dados.matriz), use_container_width=True)
    sem_regra.subheader("Sem regra de empate")
    sem_regra.plotly_chart(graficos.grafico_matriz_confusao(dados.matriz_sem_regra), use_container_width=True)

    st.header("O que pesa na decisão do modelo")
    st.plotly_chart(graficos.grafico_coeficientes(dados.coeficientes), use_container_width=True)
    st.write(dados.texto_coeficientes)

    st.header("Limitações")
    st.markdown(dados.texto_limitacoes)
