import streamlit as st

from app.controllers.avaliacao_controller import parametros_modelo

p = parametros_modelo()

st.title("4. Modelagem")

st.header("Tipo de tarefa")
st.write(
    "Classificação com 3 classes: vitória do mandante (M), empate (E) ou vitória do visitante (V). "
    "O modelo escolhido é a **regressão logística multinomial** com variáveis padronizadas, "
    "porque dá probabilidades e é explicável. A **Random Forest** com as mesmas variáveis serve de comparação."
)

st.header("Como funciona o Elo")
st.write(
    f"Todo time começa com {p['ELO_INICIAL']:.0f} pontos. Depois de cada jogo, quem surpreende ganha pontos "
    "e o adversário perde a mesma quantidade."
)
st.latex(r"esperado = \frac{1}{1 + 10^{(Elo_{visitante} - (Elo_{mandante} + mando)) / 400}}")
st.latex(r"Elo_{mandante} \leftarrow Elo_{mandante} + K \cdot (resultado - esperado)")
st.markdown(
    f"- `K = {p['K']:.0f}`: quanto o Elo muda a cada jogo.\n"
    f"- `mando = {p['VANTAGEM_MANDO']:.0f}`: pontos de bônus para o mandante no cálculo do esperado.\n"
    "- `resultado` vale 1 para vitória do mandante, 0,5 para empate e 0 para derrota.\n"
    f"- A cada nova temporada, o Elo de cada time volta {p['REGRESSAO_TEMPORADA']:.0%} do caminho até {p['ELO_INICIAL']:.0f}."
)

st.header("Variáveis do modelo")
explicacoes = {
    "diff_elo": "Elo do mandante menos Elo do visitante: a diferença de força entre os times.",
    "forma_mandante": f"Pontos por jogo do mandante nos últimos {p['JANELA_FORMA']} jogos.",
    "forma_visitante": f"Pontos por jogo do visitante nos últimos {p['JANELA_FORMA']} jogos.",
    "casa_mandante": f"Pontos por jogo do mandante em casa, nos últimos {p['JANELA_MANDO']} jogos como mandante.",
    "fora_visitante": f"Pontos por jogo do visitante fora de casa, nos últimos {p['JANELA_MANDO']} jogos como visitante.",
}
st.markdown("\n".join(f"- `{f}`: {explicacoes[f]}" for f in p["FEATURES"]))
st.caption(f"Quando um time ainda não tem jogos, usa-se {p['PPG_PADRAO']:.2f} pontos por jogo (média histórica).".replace(".", ","))

st.header("Divisão treino e teste")
st.write(
    f"Treino: temporadas de {p['PRIMEIRA_TEMPORADA_TREINO']} a {p['TEMPORADA_TESTE'] - 1}. "
    f"Teste: temporada {p['TEMPORADA_TESTE']} inteira, que o modelo nunca viu. "
    "O teste é feito rodada a rodada: o Elo segue atualizando com os resultados reais já ocorridos antes de cada jogo, "
    "o que é informação legítima de pré-jogo."
)
