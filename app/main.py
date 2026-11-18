import streamlit as st

from app.views import avaliacao_view, dados_view, modelagem_view, negocio_view, preparacao_view, simulador_view

st.set_page_config(page_title="Confrontos do Brasileirão", layout="wide")

paginas = [
    st.Page(negocio_view.render, title="1. Entendimento do negócio", url_path="negocio", default=True),
    st.Page(dados_view.render, title="2. Entendimento dos dados", url_path="dados"),
    st.Page(preparacao_view.render, title="3. Preparação dos dados", url_path="preparacao"),
    st.Page(modelagem_view.render, title="4. Modelagem", url_path="modelagem"),
    st.Page(avaliacao_view.render, title="5. Avaliação", url_path="avaliacao"),
    st.Page(simulador_view.render, title="6. Simulador e recomendação", url_path="simulador"),
]
st.navigation(paginas).run()
