import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.simulador_controller import dados_da_pagina, prever_confronto
from app.views.componentes import graficos


def render() -> None:
    st.title("6. Simulador e recomendação")

    try:
        dados = dados_da_pagina()
    except ArtefatosAusentes:
        st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
        st.stop()

    col_mandante, col_visitante = st.columns(2)
    mandante = col_mandante.selectbox("Mandante", dados.times, index=dados.indice_mandante)
    visitante = col_visitante.selectbox("Visitante", dados.times, index=dados.indice_visitante)

    try:
        previsao = prever_confronto(mandante, visitante)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.subheader(f"{mandante} x {visitante}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vitória do mandante", f"{previsao.p_mandante:.1%}")
    c2.metric("Empate", f"{previsao.p_empate:.1%}")
    c3.metric("Vitória do visitante", f"{previsao.p_visitante:.1%}")
    st.plotly_chart(
        graficos.grafico_probabilidades(previsao.p_mandante, previsao.p_empate, previsao.p_visitante),
        use_container_width=True,
    )

    st.subheader("Por que o modelo chegou nisso")
    st.write(previsao.texto_porque)

    st.subheader("Recomendação")
    st.success(dados.texto_recomendacao)
