import plotly.graph_objects as go
import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import obter_avaliacao
from app.controllers.simulador_controller import prever_confronto, times_disponiveis

st.title("6. Simulador e recomendação")

try:
    times = times_disponiveis()
    av = obter_avaliacao()
except ArtefatosAusentes:
    st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
    st.stop()

col_mandante, col_visitante = st.columns(2)
mandante = col_mandante.selectbox("Mandante", times, index=times.index("Palmeiras") if "Palmeiras" in times else 0)
visitante = col_visitante.selectbox("Visitante", times, index=times.index("Flamengo") if "Flamengo" in times else 1)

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

fig = go.Figure(
    go.Bar(
        y=["Probabilidade"] * 3,
        x=[previsao.p_mandante, previsao.p_empate, previsao.p_visitante],
        orientation="h",
        text=[f"{n} {p:.0%}" for n, p in [("Mandante", previsao.p_mandante), ("Empate", previsao.p_empate), ("Visitante", previsao.p_visitante)]],
        marker_color=["#1f77b4", "#9e9e9e", "#d62728"],
    )
)
fig.update_layout(barmode="stack", xaxis_tickformat=".0%", xaxis_range=[0, 1], height=180, showlegend=False,
                  margin=dict(t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Por que o modelo chegou nisso")
st.write(
    f"Elo: {mandante} {previsao.elo_mandante:.0f} contra {visitante} {previsao.elo_visitante:.0f}. "
    f"Forma (pontos por jogo nos últimos 5): {mandante} {previsao.forma_mandante:.2f} "
    f"e {visitante} {previsao.forma_visitante:.2f}. O mandante ainda ganha um bônus pelo mando de campo."
)

metricas = av["metricas"].set_index("modelo")
st.subheader("Recomendação")
st.success(
    f"Quando o modelo dá {av['limiar']:.0%} ou mais para um lado, ele acerta {av['acuracia_confiante']:.1%} "
    f"em 2024, mas isso vale só para {av['fracao_confiante']:.1%} dos jogos. "
    f"Para comparar: a regra do mandante acerta {metricas.loc['Sempre o mandante', 'acuracia']:.0%} sobre todos os jogos de 2024, "
    "não só sobre os jogos em que o modelo está confiante. Nos demais jogos, trate o resultado como incerto: "
    "o modelo não é uma garantia, e sim uma estimativa de probabilidade."
)
