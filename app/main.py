import streamlit as st

st.set_page_config(page_title="Confrontos do Brasileirão", layout="wide")

paginas = [
    st.Page("views/1_negocio.py", title="1. Entendimento do negócio", url_path="negocio", default=True),
    st.Page("views/2_dados.py", title="2. Entendimento dos dados", url_path="dados"),
    st.Page("views/3_preparacao.py", title="3. Preparação dos dados", url_path="preparacao"),
    st.Page("views/4_modelagem.py", title="4. Modelagem", url_path="modelagem"),
    st.Page("views/5_avaliacao.py", title="5. Avaliação", url_path="avaliacao"),
    st.Page("views/6_simulador.py", title="6. Simulador e recomendação", url_path="simulador"),
]
st.navigation(paginas).run()
