import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.formato import pct
from app.controllers.simulador_controller import conferir_jogo_2024, dados_da_pagina, prever_confronto
from app.views.componentes import graficos


def render() -> None:
    st.title("6. Simulador e recomendação")

    try:
        dados = dados_da_pagina()
    except ArtefatosAusentes:
        st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
        st.stop()

    st.caption(dados.texto_modelo)
    col_mandante, col_visitante = st.columns(2)
    mandante = col_mandante.selectbox("Mandante", dados.times, index=dados.indice_mandante)
    visitante = col_visitante.selectbox("Visitante", dados.times, index=dados.indice_visitante)

    try:
        previsao = prever_confronto(mandante, visitante)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.subheader(f"{mandante} x {visitante}")
    st.info(f"**Palpite do modelo: {previsao.palpite}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vitória do mandante", pct(previsao.p_mandante))
    c2.metric("Empate", pct(previsao.p_empate))
    c3.metric("Vitória do visitante", pct(previsao.p_visitante))
    st.plotly_chart(
        graficos.grafico_probabilidades(previsao.p_mandante, previsao.p_empate, previsao.p_visitante),
        use_container_width=True,
    )

    st.subheader("Por que o modelo chegou nisso")
    st.write(previsao.texto_porque)

    st.subheader("O palpite bateu em 2024?")
    st.write(dados.texto_evidencia)
    conferencia = conferir_jogo_2024(mandante, visitante)
    if conferencia is None:
        st.info(f"{mandante} e {visitante} não se enfrentaram com esse mando em 2024.")
    elif conferencia.acertou:
        st.success(conferencia.texto)
    else:
        st.warning(conferencia.texto)

    st.subheader("Recomendação")
    st.success(dados.texto_recomendacao)
