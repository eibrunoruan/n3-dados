# Prevendo o vencedor em confrontos do Brasileirão Série A — Design

Projeto N3 de Ciência de Dados (trabalho em grupo). Apresentação em **02/12/2026**: 10 min de apresentação + 5 min de arguição.
Requisitos: `/Users/dev/Downloads/Projeto_N3_Ciencia_de_Dados.pdf` (6 etapas do CRISP-DM, 3 gráficos de EDA, comparação com referência simples, uma limitação, dashboard/storytelling com recomendação).

## 1. Intenção

Um **simulador de confrontos**: escolhe-se dois times da Série A (ex.: Palmeiras x Flamengo, com mando definido) e o modelo devolve a probabilidade de vitória do mandante, empate e vitória do visitante.

Por trás do simulador, o projeto precisa **provar que o modelo funciona**: treina-se com 2006–2023 (2003–2005 só aquecem o Elo), esconde-se 2024, e mede-se o acerto em 2024 contra referências simples.

### Pergunta do projeto (proposta)

> Usando apenas informações disponíveis antes do jogo (força dos times, mando de campo e forma recente), conseguimos estimar o resultado de um confronto da Série A melhor do que a regra simples "o mandante sempre vence"?

### Quem se beneficia (proposta — a confirmar com o grupo)

Torcedores, jogadores de fantasy (Cartola) e imprensa esportiva que querem estimar um confronto antes da rodada, e analistas de clube que querem quantificar o peso do mando de campo e da forma recente.

## 2. Objetivos, não-objetivos e anti-objetivos

**Objetivos**
- Cobrir as 6 etapas do CRISP-DM de forma identificável na apresentação.
- Modelo de classificação de 3 classes (mandante / empate / visitante) com probabilidades.
- Validação temporal honesta: teste em 2024, nunca visto no treino.
- Simulador interativo como dashboard da etapa 6.

**Não-objetivos**
- Usar dados fora do dataset do Kaggle (decisão do grupo). Isso inclui 2025/2026.
- Prever placar exato.
- Atualização em tempo real ou previsão da temporada atual.
- Recomendação de apostas.
- Cenário "estrela fora" (jogador ausente). Discutido e **retirado pelo grupo**: o dataset não tem escalações, e a aproximação por suspensão do artilheiro daria só ~5% dos jogos.
- Slides e roteiro da apresentação (o grupo faz; o app fornece gráficos, números e texto de apoio).

**Anti-objetivos (falharia mesmo "funcionando")**
- **Vazamento de dados**: usar qualquer informação do próprio jogo (placar, estatísticas, gols, cartões da partida) como variável. Toda variável de um jogo é calculada só com jogos anteriores a ele.
- Um modelo que o grupo não consegue explicar na arguição. Qualquer integrante sorteado precisa explicar qualquer etapa.
- Vender acurácia que não existe. Futebol tem muito acaso; ~50–55% é bom resultado e deve ser apresentado assim.

## 3. Restrições

- Fonte única: Kaggle `adaoduque/campeonato-brasileiro-de-futebol` (espelho idêntico em `github.com/adaoduque/Brasileirao_Dataset`). Cobre 29/03/2003 a 08/12/2024.
- Prazo: 16 dias até 02/12.
- Ferramenta: Python (pandas, scikit-learn) — escolha do Claude, assumida porque o grupo não indicou outra. Streamlit para as telas e arquitetura MVC sem notebook — escolhas do grupo.
- Grupo de 5 integrantes → 2 perguntas na arguição; o código precisa ser legível e explicado para todos.

## 4. Dados — o que já foi verificado

| Arquivo | Linhas | Conteúdo | Cobertura |
|---|---|---|---|
| `campeonato-brasileiro-full.csv` | 8.785 jogos | data, rodada, mandante, visitante, placar, vencedor, arena, técnico, formação, estado | 2003–2024 |
| `campeonato-brasileiro-gols.csv` | 9.861 | partida, clube, atleta, minuto, tipo (pênalti / gol contra) | 2014–2024 (partida_id ≥ 4607) — só descritivo |
| `campeonato-brasileiro-cartoes.csv` | 20.953 | partida, clube, atleta, cartão (19.867 amarelos, 1.086 vermelhos), minuto | 2014–2024 — só descritivo |
| `campeonato-brasileiro-estatisticas-full.csv` | 17.570 | chutes, posse, passes, faltas, escanteios por time | só ~39% das linhas com dados reais |

**Distribuição do alvo (2003–2024):** mandante 49,6% · empate 26,4% · visitante 23,9%. Em 2024: 180 / 101 / 99.

**Problemas de qualidade encontrados (vão para a etapa 2 e 3):**
1. **Temporada ≠ ano do calendário.** A temporada 2020 (pandemia) terminou em fev/2021: o ano da data mostra 268 jogos em 2020 e 492 em 2021. É preciso derivar a coluna `temporada` (ex.: pela sequência de rodadas ou pelo ID), e não usar o ano da data.
2. **Formatos diferentes no início:** 2003–2004 com 24 times (552 jogos), 2005 com 22 (462). A partir de 2006, 20 times e 380 jogos.
3. **2016 tem 379 jogos** (Chapecoense x Atlético-MG não disputado após o acidente aéreo).
4. **`formacao_*` e `tecnico_*` vazios** em ~57% e ~52% dos jogos → descartados como variáveis.
5. **Estatísticas zeradas** na maior parte dos jogos antigos e, de todo modo, são pós-jogo (vazamento) → não usadas no modelo.
6. **Empate codificado como `"-"`** em `vencedor`.
7. **Jogadores só aparecem em gols e cartões, e só a partir de 2014.** Não há escalação.
8. 45 nomes de times distintos — conferir se há grafias diferentes para o mesmo clube.
9. Sem IDs ou jogos duplicados.

## 5. Abordagens consideradas

| Abordagem | Trade-off | Decisão |
|---|---|---|
| **A) Elo + regressão logística multinomial** | Explicável ("58% porque tem força maior e joga em casa"), combina várias variáveis, desempenho competitivo | **Escolhida pelo grupo** |
| B) Só Elo | Simples demais para a rubrica (uma variável só) | Descartada |
| C) Modelo de gols (Poisson / Dixon-Coles) | Prevê placar, mas é difícil de explicar em 5 min de arguição | Descartada |

Para "estrela fora", três caminhos foram discutidos: (1) suspensão do artilheiro como sinal medido nos dados, (2) ajuste manual no simulador, (3) escalações de outra fonte. (3) exigiria dado externo; (1) teria poucos casos (~5% dos jogos). O grupo decidiu **retirar a funcionalidade**. A falta de escalações entra como limitação na etapa 5.

## 6. Como funciona

### Preparação (etapa 3)
- Derivar `temporada`; alvo `resultado` ∈ {M, E, V} a partir dos placares.
- Normalizar nomes de times se houver grafias duplicadas.
- Ordenar todos os jogos cronologicamente; **toda variável é calculada só com jogos anteriores** (sem vazamento).

### Variáveis (pré-jogo)
- **Elo** de cada time, atualizado jogo a jogo desde 2003 (2003–2005 servem de aquecimento). Variável principal: diferença de Elo com vantagem de mando.
- **Forma recente**: pontos nos últimos 5 jogos de cada time.
- **Desempenho específico**: aproveitamento do mandante em casa e do visitante fora (janela recente).

### Modelagem (etapa 4)
- Regressão logística multinomial (scikit-learn), variáveis padronizadas.
- Modelo de comparação: Random Forest com as mesmas variáveis.
- **Regra de empate** (só muda o palpite, não as probabilidades): palpite = empate se p_E ≥ limiar; senão o lado de maior probabilidade. O limiar é escolhido em 2021–2023 (logística treinada só até 2020, limiar de maior acurácia entre 20% e 35,5%, passo de 0,5 ponto), sem olhar 2024.
- Treino: temporadas de 2006 a 2023 (2003–2005 só aquecem o Elo). Teste: temporada 2024 completa, prevista rodada a rodada (o Elo segue atualizando com os resultados reais de 2024 já ocorridos antes de cada jogo — informação legítima pré-jogo).

### Avaliação (etapa 5)
- Referências: "mandante sempre vence" (~47% em 2024) e "sorteio pela frequência histórica".
- Métricas: acurácia, log-loss (qualidade das probabilidades) e matriz de confusão.
- Duas versões do palpite lado a lado: logística pura (nunca prevê empate) e logística + regra de empate (palpite principal do app), com acertos e erros de cada modelo.
- Evidência de 2024: quantos jogos o palpite acertou e errou (total e por resultado real) e a lista dos 380 jogos com filtro Acertou/Errou.
- Interpretação: coeficientes da logística (peso do mando, do Elo, da forma).
- Limitações a apresentar: empate é a classe mais difícil (sem a regra nunca é previsto; com a regra, acerta-se pouco e o total de acertos não sobe); o dataset não tem escalações, então ausências de jogadores, lesões e troca de técnico ficam fora do modelo.

### EDA (etapa 2) — 3 gráficos com título-descoberta (propostas)
1. Distribuição M/E/V por temporada → "O mandante vence quase metade dos jogos".
2. Diferença de Elo pré-jogo × taxa de vitória do mandante → "Quanto maior a diferença de força, mais previsível o jogo".
3. Forma recente (pontos nos últimos 5 jogos) × taxa de vitória → título conforme o que os dados mostrarem.

### Simulador (etapa 6)
- App Streamlit: escolher mandante e visitante entre os 20 times da Série A 2024; exibe as 3 probabilidades em barra e o "porquê" (Elo e forma de cada time).
- Usa o modelo final retreinado com 2006–2024 (2003–2005 só aquecem o Elo) e o estado de cada time (Elo, forma) ao fim de 2024.
- Mostra o palpite do modelo (com a regra de empate e o mesmo limiar da avaliação) e, para sustentar a recomendação, o acerto em 2024 vs. referência.

## 7. Entregáveis e estrutura

**Sem notebook** (decisão do grupo): um projeto Python organizado em **MVC**, com Streamlit como camada de view. O app tem **uma página por etapa do CRISP-DM** e serve ao mesmo tempo de storytelling/dashboard da etapa 6 e de base para os slides.

```
n3-dados/
  data/raw/                    CSVs do Kaggle (não editados)
  app/
    main.py                    só set_page_config + st.navigation
    models/                    M — dados e regras de negócio (sem Streamlit nem Plotly)
      repositorio.py           carrega e limpa os CSVs (temporada, alvo, nomes de times)
      features.py              Elo, forma, aproveitamento casa/fora (só jogos anteriores)
      preditor.py              regressão logística, Random Forest, referências simples
      artefatos.py             salva e carrega os artefatos do treino
      conteudo.py              lê os textos Markdown de app/conteudo/
    conteudo/                  textos das páginas em Markdown, com placeholders para os números
    controllers/               C — um por página; entregam dados prontos às views
      negocio_controller.py  dados_controller.py  preparacao_controller.py
      modelagem_controller.py  avaliacao_controller.py  simulador_controller.py
    views/                     V — uma por página; cada uma expõe render() e só desenha
      negocio_view.py  dados_view.py  preparacao_view.py
      modelagem_view.py  avaliacao_view.py  simulador_view.py
      componentes/graficos.py  todas as figuras Plotly
  scripts/treinar.py           treina e salva o modelo final (2006–2024; 2003–2005 só aquecem o Elo) e os resultados da avaliação
  tests/                       testes de Elo, forma, vazamento, controllers, views e arquitetura
  docs/                        este design
```

Regras da arquitetura:
- Um controller e uma view por página (etapa do CRISP-DM); `main.py` só registra as páginas.
- Models não importam Streamlit nem Plotly; controllers só importam models e config.
- Cada controller expõe `dados_da_pagina()`, que devolve um `dataclass` pronto para desenhar: tabelas com colunas renomeadas, números já calculados e textos já preenchidos (o simulador também expõe `times_disponiveis()` e `prever_confronto()`).
- Views só desenham: chamam o controller, usam `componentes/graficos.py` e `st.*`; não importam models, não montam DataFrames e não escrevem números de resultado à mão.
- Os textos das páginas ficam em `app/conteudo/*.md`; números vêm de cálculo e entram por placeholders.
- O treino roda fora do app (`scripts/treinar.py`); o app só carrega os artefatos salvos, para abrir rápido na apresentação.
- Cada página traz um texto curto explicando a decisão daquela etapa, servindo de apoio aos slides e de estudo para a arguição.

## 8. Deixado para quem constrói

- Parâmetros do Elo (K, vantagem de mando, regressão à média entre temporadas).
- Tamanho da janela de forma (proposta: 5 jogos).
- Formato dos artefatos salvos (ex.: joblib + parquet/json).
- Ajustes visuais das páginas.
