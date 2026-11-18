import pandas as pd
import streamlit as st

st.title("3. Preparação dos dados")

st.header("Problemas encontrados e tratamento")
st.dataframe(
    pd.DataFrame(
        {
            "Problema": [
                "A temporada não é o ano do calendário (a de 2020 terminou em fev/2021)",
                "Formatos diferentes no início: 2003–2004 com 24 times, 2005 com 22",
                "2016 tem 379 jogos (Chapecoense x Atlético-MG não foi disputado)",
                "Formação e técnico vazios em cerca de 57% e 52% dos jogos",
                "Estatísticas zeradas nos jogos antigos e, de todo modo, só conhecidas depois do jogo",
                "Empate codificado como \"-\" na coluna de vencedor",
                "Jogadores só aparecem em gols e cartões, e só a partir de 2014",
                "45 nomes de times distintos: conferir se há grafias diferentes do mesmo clube",
                "Sem IDs ou jogos duplicados",
            ],
            "Tratamento": [
                "Jan/fev pertencem à temporada iniciada no ano anterior (derivada da data), sem usar o ano do calendário",
                "Usar 2003–2005 só como aquecimento do Elo; treinar a partir de 2006 (20 times, 380 jogos)",
                "Manter o jogo faltante como está: é um fato, não um erro",
                "Descartar as colunas como variáveis",
                "Não usar: seria vazamento de dados",
                "Criar o alvo resultado (M, E ou V) a partir dos placares",
                "Não usar jogadores no modelo; a falta de escalações vira limitação",
                "Conferido: 45 nomes distintos, sem grafias duplicadas para o mesmo clube; nenhuma normalização necessária (só remoção de espaços nas pontas)",
                "Nenhum tratamento necessário",
            ],
        }
    ),
    hide_index=True,
    use_container_width=True,
)

st.header("Regra de não vazamento")
st.warning(
    "Toda variável de um jogo é calculada só com jogos anteriores a ele. "
    "Nenhuma informação do próprio jogo (placar, gols, cartões, estatísticas) entra como variável. "
    "Para isso, todos os jogos são ordenados cronologicamente e o estado de cada time (Elo e pontos recentes) "
    "é lido antes de registrar o resultado do jogo."
)
