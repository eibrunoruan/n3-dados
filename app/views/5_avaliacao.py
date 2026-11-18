import plotly.express as px
import streamlit as st

from app.controllers import ArtefatosAusentes
from app.controllers.avaliacao_controller import obter_avaliacao

st.title("5. Avaliação")

try:
    av = obter_avaliacao()
except ArtefatosAusentes:
    st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")
    st.stop()

metricas = av["metricas"].set_index("modelo")
logistica = metricas.loc["Regressão logística"]
referencia = metricas.loc["Sempre o mandante"]
limiar = av["limiar"]

st.header("Comparação com as referências (temporada 2024)")
st.dataframe(
    av["metricas"],
    hide_index=True,
    column_config={
        "modelo": "Modelo",
        "acuracia": st.column_config.NumberColumn("Acurácia", format="percent"),
        "log_loss": st.column_config.NumberColumn("Log-loss (menor é melhor)", format="%.3f"),
    },
)
st.write(
    f"A regressão logística acerta {logistica.acuracia:.1%} dos jogos, contra {referencia.acuracia:.1%} da regra "
    f'"Sempre o mandante". O ganho em acerto é pequeno: futebol tem muito acaso. '
    f"O ganho mais claro está nas probabilidades: o log-loss cai de {referencia.log_loss:.3f} para {logistica.log_loss:.3f}, "
    "ou seja, os percentuais do modelo são mais bem calibrados que os da regra do mandante."
)

st.header("Quando o modelo está confiante")
st.metric(
    f"Acurácia quando a maior probabilidade é ≥ {limiar:.0%}",
    f"{av['acuracia_confiante']:.1%}",
    help=f"Vale para {av['fracao_confiante']:.1%} dos jogos de 2024.",
)
st.write(
    f"Nos {av['fracao_confiante']:.1%} dos jogos em que o modelo dá {limiar:.0%} ou mais para um lado, "
    f"ele acerta {av['acuracia_confiante']:.1%}. "
    f"Atenção: esse número vale só para esse subconjunto; a acurácia sobre todos os jogos de 2024 é a da tabela acima ({logistica.acuracia:.1%}). "
    "Nos demais jogos o modelo é menos conclusivo."
)

st.header("Matriz de confusão da regressão logística")
classes = ["Empate", "Mandante", "Visitante"]
matriz = av["matrizes"]["Regressão logística"]
fig_matriz = px.imshow(
    matriz,
    x=classes,
    y=classes,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={"x": "Previsto", "y": "Real", "color": "Jogos"},
)
st.plotly_chart(fig_matriz, use_container_width=True)

st.header("O que pesa na decisão do modelo")
coef = av["coeficientes"].rename(columns={"E": "Empate", "M": "Mandante", "V": "Visitante"})
fig_coef = px.bar(
    coef.reset_index(names="variável").melt(id_vars="variável", var_name="classe", value_name="coeficiente"),
    x="variável",
    y="coeficiente",
    color="classe",
    barmode="group",
    title="Coeficientes da regressão logística (variáveis padronizadas)",
)
st.plotly_chart(fig_coef, use_container_width=True)
st.write(
    "Coeficientes positivos aumentam a chance daquela classe. A diferença de Elo é de longe a variável mais forte: "
    "favorece o mandante e prejudica o visitante. As demais têm peso muito menor."
)

st.header("Limitações")
st.markdown(
    "- Empates raramente são previstos: é a classe mais difícil de separar.\n"
    "- O dataset não tem escalações: ausências de jogadores, lesões e troca de técnico ficam fora do modelo."
)
