import streamlit as st

from app.controllers.modelagem_controller import dados_da_pagina


def render() -> None:
    dados = dados_da_pagina()
    st.title("4. Modelagem")

    st.header("Tipo de tarefa")
    st.write(dados.tipo_tarefa)

    st.header("Como funciona o Elo")
    st.write(dados.intro_elo)
    st.latex(r"esperado = \frac{1}{1 + 10^{(Elo_{visitante} - (Elo_{mandante} + mando)) / 400}}")
    st.latex(r"Elo_{mandante} \leftarrow Elo_{mandante} + K \cdot (resultado - esperado)")
    st.markdown(dados.parametros_elo)

    st.header("Variáveis do modelo")
    st.markdown(dados.variaveis)
    st.caption(dados.legenda_variaveis)

    st.header("Divisão treino e teste")
    st.write(dados.treino_teste)

    st.header("Regra de empate")
    if dados.regra_empate is None:
        st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
    else:
        st.write(dados.regra_empate)
