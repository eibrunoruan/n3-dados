import streamlit as st

st.title("1. Entendimento do negócio")

st.header("Contexto")
st.write(
    "O Campeonato Brasileiro Série A tem muito acaso: o time mais forte nem sempre vence. "
    "Este projeto monta um **simulador de confrontos**: escolhem-se dois times, com mando de campo definido, "
    "e o modelo devolve a probabilidade de vitória do mandante, de empate e de vitória do visitante."
)

st.header("Quem se beneficia")
st.write(
    "Torcedores, jogadores de fantasy (Cartola) e imprensa esportiva que querem estimar um confronto antes da rodada, "
    "e analistas de clube que querem quantificar o peso do mando de campo e da forma recente."
)

st.header("Pergunta do projeto")
st.info(
    "Usando apenas informações disponíveis antes do jogo (força dos times, mando de campo e forma recente), "
    "conseguimos estimar o resultado de um confronto da Série A melhor do que a regra simples "
    '"o mandante sempre vence"?'
)

st.header("O que este projeto não faz")
st.markdown(
    "- Não prevê placar exato nem recomenda apostas.\n"
    "- Não usa dados fora do dataset do Kaggle (nada de 2025/2026).\n"
    "- Não promete acerto alto: futebol tem muito acaso e o resultado será apresentado como ele é."
)
