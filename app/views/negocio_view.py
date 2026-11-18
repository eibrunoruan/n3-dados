import streamlit as st

from app.controllers.negocio_controller import dados_da_pagina


def render() -> None:
    dados = dados_da_pagina()
    st.title("1. Entendimento do negócio")

    st.header("Contexto")
    st.write(dados.contexto)

    st.header("Quem se beneficia")
    st.write(dados.beneficiados)

    st.header("Pergunta do projeto")
    st.info(dados.pergunta)

    st.header("O que este projeto não faz")
    st.markdown(dados.limites)
