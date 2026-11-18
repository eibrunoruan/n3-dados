import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import dados_da_pagina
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
            "Log-loss (menor é melhor)": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.write(dados.texto_comparacao)

    st.header("Quando o modelo está confiante")
    st.metric(dados.rotulo_confianca, dados.valor_confianca, help=dados.ajuda_confianca)
    st.write(dados.texto_confianca)

    st.header("Matriz de confusão da regressão logística")
    st.plotly_chart(graficos.grafico_matriz_confusao(dados.matriz), use_container_width=True)

    st.header("O que pesa na decisão do modelo")
    st.plotly_chart(graficos.grafico_coeficientes(dados.coeficientes), use_container_width=True)
    st.write(dados.texto_coeficientes)

    st.header("Limitações")
    st.markdown(dados.texto_limitacoes)
