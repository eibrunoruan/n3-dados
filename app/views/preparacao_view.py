import streamlit as st

from app.controllers.preparacao_controller import dados_da_pagina


def render() -> None:
    dados = dados_da_pagina()
    st.title("3. Preparação dos dados")

    st.header("Problemas encontrados e tratamento")
    st.dataframe(dados.problemas, hide_index=True, use_container_width=True)

    st.header("Regra de não vazamento")
    st.warning(dados.regra_vazamento)
