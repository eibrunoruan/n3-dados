# Roteiro da apresentação N3 (Grupo 4)

São 10 min de fala e 5 min de perguntas. Cada um fala só a sua parte, mas **todo mundo precisa saber o projeto inteiro**, porque a professora sorteia quem responde.

| Quem | Slides | Tempo |
|---|---|---|
| Bruno | 1 a 3 | ~1min30 |
| João Dalri | 4 a 7 | ~2min30 |
| Vinicius Bueno | 8 e 9 | ~2min |
| João Círico | 10 e 11 | ~2min |
| Otavio Santos | 12 a 15 | ~2min30 |

---

## Bruno (slides 1 a 3)

**Slide 1: Capa**
"Boa noite, somos o grupo 4: eu, João Dalri, Vinicius, João Círico e Otavio. O projeto prevê o resultado de jogos do Brasileirão Série A (vitória do mandante, empate ou vitória do visitante) usando só informação de antes do jogo. Seguimos as 6 etapas do CRISP-DM."

**Slide 2: Negócio**
- No futebol o time mais forte nem sempre vence, tem muito acaso.
- Quem usa: jogador de Cartola, imprensa, torcedor e analista de clube.
- O projeto não prevê placar, não recomenda aposta e usa só dados até 2024.
- Por isso tratamos o problema como classificação em 3 resultados.

**Slide 3: Pergunta**
- Ler a pergunta do slide.
- "A régua é chutar sempre o mandante, que acertou 47,4% em 2024. O modelo precisa passar disso."
- Passar a palavra para o João Dalri.

---

## João Dalri (slides 4 a 7)

**Slide 4: Dados**
- Fonte: dataset do Adão Duque no Kaggle, com 8.785 jogos de 2003 a 2024.
- Principais variáveis: data, mandante, visitante, placar e vencedor.
- Problemas encontrados:
  - formação vazia em 57% dos jogos e técnico vazio em 52%;
  - estatísticas reais em só 39% das linhas;
  - a temporada não bate com o ano (a de 2020 acabou em fev/2021);
  - formato diferente de 2003 a 2005;
  - empate gravado como "-".

**Slide 5: Gráfico 1**
- Em toda temporada o mandante venceu entre 43,9% e 54,7% dos jogos, com média de 49,5%.
- É uma vantagem estável. Por isso o mando entra no modelo, e "sempre o mandante" vira a referência.

**Slide 6: Gráfico 2**
- Elo é uma pontuação de força: sobe quando o time vence e cai quando perde.
- Numa diferença de 100 a 200 pontos de Elo, o mandante vence 31% quando é o mais fraco e 67% quando é o mais forte.
- As pontas do gráfico têm poucos jogos, então não confiamos nelas.
- A diferença de Elo vira a variável principal.

**Slide 7: Gráfico 3**
- Forma é a média de pontos por jogo nos últimos 5 jogos.
- Com forma parecida, o mandante vence ~50%. Com forma bem melhor, ~62%.
- Sobe menos que o Elo (os dois gráficos usam a mesma escala), então a forma entra como complemento.
- Passar a palavra para o Vinicius.

---

## Vinicius Bueno (slides 8 e 9)

**Slide 8: Preparação**
- Cada problema virou um tratamento (seguir a tabela):
  - temporada calculada pela data;
  - 2003 a 2005 só aquecem o Elo, e o treino começa em 2006;
  - técnico e formação descartados;
  - posse e chutes descartados, porque só existem depois do jogo (seria vazamento);
  - empate recriado a partir do placar;
  - não havia duplicatas.
- Resultado: 6.839 jogos de treino.

**Slide 9: Variáveis**
- São 5 variáveis: diferença de Elo, forma dos dois times, aproveitamento do mandante em casa e aproveitamento do visitante fora.
- Regra contra vazamento: os jogos ficam em ordem de data, e o estado de cada time é lido antes de registrar o resultado.
- Elo: todo time começa com 1500, quem surpreende ganha pontos e, a cada temporada, o Elo volta 1/3 do caminho até 1500.
- Passar a palavra para o João Círico.

---

## João Círico (slides 10 e 11)

**Slide 10: Modelagem**
- Classificação em 3 classes.
- Regressão logística multinomial: dá a probabilidade de cada resultado e dá para explicar.
- Random Forest só para comparar.
- Treino de 2006 a 2023 e teste em 2024 inteira (380 jogos que o modelo nunca viu).
- Divisão por tempo, não aleatória: a aleatória usaria jogos do futuro para prever o passado.

**Slide 11: Regra de empate**
- Sem ajuste, o modelo nunca chuta empate, porque a chance de empate nunca é a maior das três.
- Regra: o palpite é empate quando a chance de empate é de 29,5% ou mais.
- O limiar foi escolhido nas temporadas de 2021 a 2023, sem olhar 2024.
- A regra muda só o palpite, não as probabilidades.
- Passar a palavra para o Otavio.

---

## Otavio Santos (slides 12 a 15)

**Slide 12: Avaliação**
- Duas métricas: acurácia (% de acertos) e log-loss (qualidade das probabilidades; menor é melhor).
- "Sempre o mandante" acerta 47,4%. A logística acerta 48,7%. O ganho é pequeno porque futebol tem acaso.
- O ganho maior está no log-loss: de 1,058 para 1,027.
- A Random Forest foi pior nas duas métricas, então ficamos com a logística.
- Com a regra de empate foram 181 acertos, contra 185 sem ela. Mantivemos a regra porque ela foi escolhida antes do teste.

**Slide 13: Interpretação**
- Quando o modelo dá 55% ou mais para um lado, o mandante vence 60,7%. Nos outros jogos, vence 41,1%.
- Ou seja, o modelo separa jogo previsível de jogo incerto.
- Nesses jogos o palpite foi sempre o mandante. O ganho está em saber em quais jogos confiar, não em acertar mais.
- Limitação: não temos escalação, lesão nem troca de técnico, e o empate é difícil de prever (68 previstos, 21 certos).

**Slide 14: Resultado**
- Dashboard em Streamlit com um simulador: escolhem-se os dois times e ele mostra a probabilidade de cada resultado.
- Botafogo x Cuiabá: 70% para o Botafogo, jogo previsível.
- Palmeiras x Flamengo: 50% para o Palmeiras, jogo incerto.
- Recomendação: usar o modelo para decidir em quais jogos confiar no favorito.

**Slide 15: Conclusão**
- "Em acerto, o modelo ganha só um pouco. Em probabilidade, ganha."
- "Obrigado. Perguntas?"

---

## Cola para as perguntas (todos)

- **Por que regressão logística?** Dá probabilidade, é explicável e foi melhor que a Random Forest (48,7% contra 47,1%).
- **Por que testar em 2024 e não dividir aleatoriamente?** Para não usar o futuro para prever o passado.
- **O que é log-loss?** É uma métrica que pune quem dá probabilidade alta para o resultado errado. Menor é melhor.
- **Por que manter a regra de empate se ela piorou?** Ela foi escolhida antes do teste. Mudar depois seria ajustar o modelo olhando a prova.
- **Por que não usar posse e chutes?** Esses dados só existem depois do jogo, então seria vazamento.
- **Qual variável mais pesa?** A diferença de Elo, com peso cerca de 10 vezes maior que o das outras.
- **Como funciona o Elo?** Começa em 1500, K = 20, bônus de 60 pontos para o mandante e, a cada temporada, volta 1/3 do caminho até 1500.
- **Por que treinar só a partir de 2006?** De 2003 a 2005 o campeonato tinha 24 e 22 times.
- **Qual a limitação?** Não temos escalação, lesão nem técnico, e o empate é difícil de prever.
