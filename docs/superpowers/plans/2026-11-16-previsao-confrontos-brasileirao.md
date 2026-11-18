# Previsão de Confrontos do Brasileirão — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** App Streamlit em arquitetura MVC com uma página por etapa do CRISP-DM, cujo modelo (Elo + regressão logística) prevê mandante/empate/visitante na Série A, validado em 2024 contra referências simples, e com um simulador de confrontos.

**Architecture:** `app/models` carrega e limpa os CSVs, calcula variáveis pré-jogo (Elo, forma) e treina/avalia modelos. `app/controllers` orquestra e entrega dados prontos. `app/views` são páginas Streamlit que só desenham. O treino roda em `scripts/treinar.py` e grava artefatos em `artefatos/`; o app só os carrega.

**Tech Stack:** Python 3.12 (via `uv`), pandas 2.2.3, scikit-learn 1.5.2, streamlit 1.40.2, plotly 5.24.1, joblib 1.4.2, pytest 8.3.3.

**Spec:** `docs/superpowers/specs/2026-11-16-previsao-confrontos-brasileirao-design.md`

## Global Constraints

- Fonte única: dataset Kaggle `adaoduque/campeonato-brasileiro-de-futebol`. Nenhum dado externo (nem 2025/2026).
- Sem vazamento: toda variável de um jogo usa só jogos com `data_hora` anterior a ele. Placar, estatísticas, gols e cartões do próprio jogo nunca entram no modelo.
- Treino: temporadas 2006–2023 (2003–2005 só aquecem o Elo). Teste: temporada 2024 (380 jogos). Modelo final do simulador: 2006–2024.
- Alvo: `resultado` ∈ {`"M"`, `"E"`, `"V"`}; ordem de classes do scikit-learn: `["E", "M", "V"]`.
- Views não importam `app.models`; passam por `app.controllers`.
- Textos das páginas em português; títulos dos gráficos de EDA expressam a descoberta (ex.: "Jogar em casa vale quase metade das vitórias").
- O diretório não é repositório git: **não há passos de commit**. Se o grupo quiser git, `git init` antes da Task 1 e commitar ao fim de cada task.

## Fatos do dataset que o código depende (já verificados)

- `campeonato-brasileiro-full.csv`: 8.785 linhas, colunas `ID, rodata, data (dd/mm/aaaa), hora (HH:MM), mandante, visitante, formacao_*, tecnico_*, vencedor, arena, mandante_Placar, visitante_Placar, mandante_Estado, visitante_Estado`. Empate em `vencedor` é `"-"`.
- Linhas **não** estão em ordem cronológica (22 inversões de data) → ordenar por `data_hora`, desempate por `ID`.
- Regra de temporada: `ano - 1 se mês <= 2 senão ano`. Resulta em 552/552/462 jogos em 2003/2004/2005, 379 em 2016 e 380 em todas as demais (incl. 2020, que terminou em fev/2021).
- Nomes de times são consistentes (45 distintos, sem grafias duplicadas).
- Distribuição 2024: M=180, E=101, V=99.

## Review Focus

1. Simulador com o mesmo time nos dois lados → mensagem de erro na tela, sem traceback (teste na Task 5 e na Task 6).
2. App aberto antes de rodar `scripts/treinar.py` → páginas 5 e 6 mostram "rode `uv run python scripts/treinar.py`" em vez de quebrar (teste na Task 5).
3. CSV fora de ordem cronológica → features calculadas na ordem errada vazariam informação (teste na Task 1).
4. Temporada 2020 cruzando o ano → seria dividida em duas e quebraria a regressão do Elo e o split (teste na Task 1).
5. Time que aparece pela primeira vez (sem histórico) → Elo inicial e forma padrão, sem NaN (teste na Task 2).

---

### Task 1: Projeto, dados e repositório

**Files:**
- Create: `pyproject.toml`, `app/__init__.py`, `app/config.py`, `app/models/__init__.py`, `app/models/repositorio.py`, `data/raw/*.csv`, `README.md`
- Test: `tests/test_repositorio.py`

**Interfaces:**
- Produces:
  - `app.config`: `RAIZ: Path`, `DADOS_RAW: Path = RAIZ / "data/raw"`, `ARTEFATOS: Path = RAIZ / "artefatos"`
  - `carregar_bruto(caminho: Path = DADOS_RAW / "campeonato-brasileiro-full.csv") -> pd.DataFrame` (CSV como veio, tudo string)
  - `carregar_partidas(caminho: Path = <idem>) -> pd.DataFrame` com colunas `id:int, temporada:int, rodada:int, data_hora:datetime64, mandante:str, visitante:str, gols_mandante:int, gols_visitante:int, resultado:str, arena:str`, ordenado por `(data_hora, id)`, índice 0..n-1
  - `temporada_de(data: pd.Timestamp) -> int`

- [ ] **Step 1: Setup**
  - `pyproject.toml`: projeto `n3-dados`, `requires-python = ">=3.12"`, dependências com as versões da Tech Stack, pacote `app`; `[tool.pytest.ini_options] pythonpath = ["."]`.
  - `uv sync` (cria `.venv` com Python 3.12).
  - Copiar os 4 CSVs de `/private/tmp/claude-501/-Users-dev-Projetos-n3-dados/67509c87-b5bf-4b64-a68f-7d948e627cd5/scratchpad/ds/campeonato-brasileiro-*.csv` para `data/raw/` (são do repositório GitHub do mesmo autor do dataset Kaggle). **Não** copiar `BRA.csv`.
  - `README.md`: fonte (link Kaggle), como instalar (`uv sync`), treinar (`uv run python scripts/treinar.py`), rodar (`uv run streamlit run app/main.py`) e testar (`uv run pytest`).

- [ ] **Step 2: Escrever testes que falham** (`tests/test_repositorio.py`)

```python
def test_temporada_de_jan_fev_pertence_ao_ano_anterior():
    assert temporada_de(pd.Timestamp("2021-01-26")) == 2020
    assert temporada_de(pd.Timestamp("2021-02-25")) == 2020
    assert temporada_de(pd.Timestamp("2003-03-29")) == 2003
    assert temporada_de(pd.Timestamp("2024-12-08")) == 2024

def test_jogos_por_temporada():
    contagem = carregar_partidas().groupby("temporada").size()
    assert contagem[2003] == 552 and contagem[2005] == 462
    assert contagem[2016] == 379
    assert contagem[2020] == 380 and contagem[2021] == 380
    assert contagem[2024] == 380
    assert len(contagem) == 22

def test_ordenado_cronologicamente():
    df = carregar_partidas()
    assert df["data_hora"].is_monotonic_increasing

def test_resultado_derivado_do_placar():
    df = carregar_partidas()
    assert set(df["resultado"]) == {"M", "E", "V"}
    assert (df.loc[df.resultado == "M", "gols_mandante"] > df.loc[df.resultado == "M", "gols_visitante"]).all()
    assert (df.loc[df.resultado == "E", "gols_mandante"] == df.loc[df.resultado == "E", "gols_visitante"]).all()
    assert df[df.temporada == 2024]["resultado"].value_counts().to_dict() == {"M": 180, "E": 101, "V": 99}
```

- [ ] **Step 3: Rodar** `uv run pytest tests/test_repositorio.py -v` → FAIL (import).

- [ ] **Step 4: Implementar** `app/config.py` e `app/models/repositorio.py`. `resultado` vem dos placares (não da coluna `vencedor`). `arena` com `.str.strip()` (há espaço inicial).

- [ ] **Step 5: Rodar** `uv run pytest tests/test_repositorio.py -v` → 4 PASS.

---

### Task 2: Variáveis pré-jogo (Elo e forma)

**Files:**
- Create: `app/models/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `carregar_partidas()` (Task 1)
- Produces:
  - Constantes: `ELO_INICIAL = 1500.0`, `K = 20.0`, `VANTAGEM_MANDO = 60.0`, `REGRESSAO_TEMPORADA = 1/3`, `JANELA_FORMA = 5`, `JANELA_MANDO = 10`, `PPG_PADRAO = 1.37`
  - `FEATURES = ["diff_elo", "forma_mandante", "forma_visitante", "casa_mandante", "fora_visitante"]`
  - `@dataclass class EstadoTimes` com `elo: dict[str, float]`, `pontos: dict[str, list[int]]`, `pontos_casa: dict[str, list[int]]`, `pontos_fora: dict[str, list[int]]`, `temporada: int | None`; métodos:
    - `features_confronto(mandante: str, visitante: str) -> dict[str, float]` → chaves `FEATURES` + `elo_mandante`, `elo_visitante`
    - `registrar(mandante: str, visitante: str, resultado: str) -> None`
    - `avancar_temporada(nova: int) -> None`
    - `to_dict() -> dict` / `@classmethod from_dict(d: dict) -> EstadoTimes` (JSON-serializável)
  - `calcular_features(partidas: pd.DataFrame) -> tuple[pd.DataFrame, EstadoTimes]` → cópia de `partidas` + colunas de `features_confronto`; estado ao fim do último jogo

Regras (as que o teste não determina sozinho):
- `diff_elo = elo_mandante - elo_visitante` (sem somar o mando; o modelo aprende o mando pelo intercepto).
- Esperado do mandante: `E = 1 / (1 + 10 ** ((elo_v - (elo_m + VANTAGEM_MANDO)) / 400))`; `S` = 1 / 0,5 / 0; `elo_m += K*(S-E)`, `elo_v -= K*(S-E)`.
- `avancar_temporada`: `elo = ELO_INICIAL + (elo - ELO_INICIAL) * (1 - REGRESSAO_TEMPORADA)` para todos; listas de pontos mantidas.
- Forma = média de pontos nos últimos `JANELA_FORMA` jogos do time (qualquer mando); `casa_mandante` = média nos últimos `JANELA_MANDO` jogos em casa do mandante; `fora_visitante` idem fora do visitante. Sem histórico → `PPG_PADRAO`. Time novo → `ELO_INICIAL`.
- `calcular_features`: percorre em ordem; ao mudar `temporada` chama `avancar_temporada`; calcula features **antes** de `registrar`.

- [ ] **Step 1: Escrever testes que falham**

```python
def _jogos(linhas):  # (temporada, mandante, visitante, resultado)
    return pd.DataFrame([{"temporada": t, "mandante": m, "visitante": v, "resultado": r,
                          "data_hora": pd.Timestamp("2010-05-01") + pd.Timedelta(days=i)}
                         for i, (t, m, v, r) in enumerate(linhas)])

def test_elo_apos_vitoria_do_mandante():
    _, est = calcular_features(_jogos([(2010, "A", "B", "M")]))
    assert est.elo["A"] == pytest.approx(1508.29, abs=0.01)
    assert est.elo["B"] == pytest.approx(1491.71, abs=0.01)

def test_regressao_entre_temporadas():
    df, _ = calcular_features(_jogos([(2010, "A", "B", "M"), (2011, "A", "B", "E")]))
    assert df.loc[1, "elo_mandante"] == pytest.approx(1505.53, abs=0.01)

def test_forma_usa_ultimos_5_jogos():
    linhas = [(2010, "A", f"X{i}", r) for i, r in enumerate("MMEVMM")] + [(2010, "A", "B", "E")]
    df, _ = calcular_features(_jogos(linhas))
    assert df.iloc[-1]["forma_mandante"] == pytest.approx(2.0)   # M,E,V,M,M → 10/5

def test_time_sem_historico():
    df, _ = calcular_features(_jogos([(2010, "Novo", "Outro", "V")]))
    linha = df.iloc[0]
    assert linha["elo_mandante"] == 1500.0 and linha["diff_elo"] == 0.0
    assert linha["forma_mandante"] == PPG_PADRAO and linha["casa_mandante"] == PPG_PADRAO
    assert not df[FEATURES].isna().any().any()

def test_sem_vazamento_resultado_do_jogo_nao_altera_suas_features():
    linhas = [(2010, "A", "B", "M"), (2010, "B", "A", "V"), (2010, "A", "B", "M")]
    df1, _ = calcular_features(_jogos(linhas))
    df2, _ = calcular_features(_jogos(linhas[:-1] + [(2010, "A", "B", "V")]))
    pd.testing.assert_series_equal(df1.iloc[-1][FEATURES], df2.iloc[-1][FEATURES])

def test_estado_serializa_ida_e_volta():
    _, est = calcular_features(_jogos([(2010, "A", "B", "M")]))
    assert EstadoTimes.from_dict(json.loads(json.dumps(est.to_dict()))) == est

def test_dataset_real_sem_nan():
    df, _ = calcular_features(carregar_partidas())
    assert not df[FEATURES].isna().any().any() and len(df) == 8785
```

- [ ] **Step 2: Rodar** `uv run pytest tests/test_features.py -v` → FAIL.
- [ ] **Step 3: Implementar** `app/models/features.py`.
- [ ] **Step 4: Rodar** `uv run pytest tests/test_features.py -v` → 7 PASS.

---

### Task 3: Modelos e avaliação

**Files:**
- Create: `app/models/preditor.py`
- Test: `tests/test_preditor.py`

**Interfaces:**
- Consumes: `FEATURES`, `calcular_features` (Task 2), `carregar_partidas` (Task 1)
- Produces:
  - `PRIMEIRA_TEMPORADA_TREINO = 2006`, `TEMPORADA_TESTE = 2024`, `CLASSES = ["E", "M", "V"]`, `LIMIAR_CONFIANCA = 0.55`
  - `dividir_treino_teste(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `criar_modelos() -> dict[str, BaseEstimator]` com chaves exatamente: `"Sempre o mandante"` (`DummyClassifier(strategy="prior")`), `"Sorteio por frequência"` (`DummyClassifier(strategy="stratified", random_state=42)`), `"Regressão logística"` (`Pipeline([StandardScaler(), LogisticRegression(max_iter=1000)])`), `"Random Forest"` (`RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42)`)
  - `@dataclass class ResultadoAvaliacao`: `metricas: pd.DataFrame` (colunas `modelo, acuracia, log_loss`; `log_loss` = NaN para "Sorteio por frequência"), `matrizes: dict[str, list[list[int]]]` (linhas = real, colunas = previsto, ordem `CLASSES`), `previsoes: pd.DataFrame` (jogos de teste com `mandante, visitante, data_hora, resultado, p_E, p_M, p_V, previsto` da regressão logística), `coeficientes: pd.DataFrame` (índice `FEATURES`, colunas `CLASSES`, coeficientes padronizados da logística), `acuracia_confiante: float`, `fracao_confiante: float` (acurácia e fração dos jogos de teste em que `max(p) >= LIMIAR_CONFIANCA`)
  - `avaliar(df: pd.DataFrame) -> ResultadoAvaliacao` (divide, treina os 4 modelos, avalia em 2024)
  - `treinar_final(df: pd.DataFrame) -> Pipeline` (logística com temporadas 2006–2024)

- [ ] **Step 1: Escrever testes que falham**

```python
@pytest.fixture(scope="module")
def dados():
    return calcular_features(carregar_partidas())[0]

def test_divisao_temporal(dados):
    treino, teste = dividir_treino_teste(dados)
    assert treino.temporada.min() == 2006 and treino.temporada.max() == 2023
    assert (teste.temporada == 2024).all() and len(teste) == 380

def test_avaliacao_compara_quatro_modelos(dados):
    res = avaliar(dados)
    assert list(res.metricas.modelo) == ["Sempre o mandante", "Sorteio por frequência", "Regressão logística", "Random Forest"]
    assert res.metricas.acuracia.between(0, 1).all()
    mand = res.metricas.set_index("modelo").loc["Sempre o mandante", "acuracia"]
    assert mand == pytest.approx(180 / 380)
    assert np.isnan(res.metricas.set_index("modelo").loc["Sorteio por frequência", "log_loss"])
    assert sum(map(sum, res.matrizes["Regressão logística"])) == 380
    assert list(res.coeficientes.index) == FEATURES and list(res.coeficientes.columns) == CLASSES
    assert np.allclose(res.previsoes[["p_E", "p_M", "p_V"]].sum(axis=1), 1)
    assert 0 <= res.fracao_confiante <= 1

def test_modelo_final_usa_2024(dados):
    modelo = treinar_final(dados)
    assert list(modelo.classes_) == CLASSES
```

- [ ] **Step 2: Rodar** `uv run pytest tests/test_preditor.py -v` → FAIL.
- [ ] **Step 3: Implementar** `app/models/preditor.py`.
- [ ] **Step 4: Rodar** `uv run pytest tests/test_preditor.py -v` → 3 PASS. Anotar a tabela de métricas impressa (`print(res.metricas)` em execução manual) para o resumo final — **não** é critério de aprovação o modelo vencer a referência; o resultado é o que for.

---

### Task 4: Script de treino e artefatos

**Files:**
- Create: `scripts/treinar.py`, `app/models/artefatos.py`
- Test: `tests/test_artefatos.py`

**Interfaces:**
- Consumes: Tasks 1–3
- Produces (em `app/models/artefatos.py`):
  - `salvar(resultado: ResultadoAvaliacao, modelo: Pipeline, estado: EstadoTimes, times_2024: list[str], destino: Path = ARTEFATOS) -> None` → grava `avaliacao.json` (métricas, matrizes, coeficientes, `acuracia_confiante`, `fracao_confiante`, `limiar`), `previsoes_2024.csv`, `modelo_final.joblib`, `estado_times.json` (inclui `times_2024`)
  - `class ArtefatosAusentes(Exception)`
  - `carregar_avaliacao(origem: Path = ARTEFATOS) -> dict` (inclui chave `previsoes: pd.DataFrame`), `carregar_simulador(origem: Path = ARTEFATOS) -> tuple[Pipeline, EstadoTimes, list[str]]`; ambos levantam `ArtefatosAusentes` se faltar arquivo
- `scripts/treinar.py`: `main()` → carrega, calcula features, `avaliar`, `treinar_final`, `estado.avancar_temporada(2025)`, times = mandantes de 2024 ordenados, `salvar`; imprime a tabela de métricas.

- [ ] **Step 1: Escrever testes que falham**

```python
def test_carregar_sem_artefatos(tmp_path):
    with pytest.raises(ArtefatosAusentes):
        carregar_avaliacao(tmp_path)
    with pytest.raises(ArtefatosAusentes):
        carregar_simulador(tmp_path)

def test_salvar_e_carregar(tmp_path):
    df = calcular_features(carregar_partidas())[0]
    res, modelo = avaliar(df), treinar_final(df)
    _, estado = calcular_features(carregar_partidas())
    salvar(res, modelo, estado, ["Flamengo", "Palmeiras"], tmp_path)
    av = carregar_avaliacao(tmp_path)
    assert len(av["previsoes"]) == 380 and av["limiar"] == 0.55
    m, est, times = carregar_simulador(tmp_path)
    assert times == ["Flamengo", "Palmeiras"] and est.elo == estado.elo
```

- [ ] **Step 2: Rodar** `uv run pytest tests/test_artefatos.py -v` → FAIL.
- [ ] **Step 3: Implementar** `app/models/artefatos.py` e `scripts/treinar.py`; adicionar `artefatos/` ao `.gitignore`.
- [ ] **Step 4: Rodar** `uv run pytest tests/test_artefatos.py -v` → 2 PASS; depois `uv run python scripts/treinar.py` → imprime 4 linhas de métricas e cria os 4 arquivos em `artefatos/`.

---

### Task 5: Controllers

**Files:**
- Create: `app/controllers/__init__.py`, `app/controllers/eda_controller.py`, `app/controllers/avaliacao_controller.py`, `app/controllers/simulador_controller.py`
- Test: `tests/test_controllers.py`

**Interfaces:**
- Consumes: Tasks 1–4
- Produces:
  - `eda_controller`:
    - `partidas_com_features() -> pd.DataFrame`
    - `perfil_qualidade() -> pd.DataFrame` (colunas `coluna, tipo, pct_vazio`, uma linha por coluna do CSV bruto; `pct_vazio` em 0–100 contando strings vazias/espaços)
    - `resultados_por_temporada(df: pd.DataFrame) -> pd.DataFrame` (`temporada, resultado, pct`; pct somando 100 por temporada)
    - `vitoria_por_diff_elo(df: pd.DataFrame) -> pd.DataFrame` (`faixa:str, pct_vitoria_mandante, jogos`; faixas de 100 pontos de -300 a +300, extremos abertos: `"< -300"`, `"-300 a -200"`, …, `"> 300"`; usa temporadas ≥ 2006)
    - `vitoria_por_forma(df: pd.DataFrame) -> pd.DataFrame` (`faixa, pct_vitoria_mandante, jogos`; `forma_mandante - forma_visitante` em faixas de 0,5 de -2 a +2; temporadas ≥ 2006)
  - `avaliacao_controller`: `obter_avaliacao() -> dict` (repassa `carregar_avaliacao`; propaga `ArtefatosAusentes`)
  - `simulador_controller`:
    - `@dataclass class Previsao`: `p_mandante, p_empate, p_visitante: float`, `elo_mandante, elo_visitante, forma_mandante, forma_visitante: float`
    - `times_disponiveis() -> list[str]`
    - `prever_confronto(mandante: str, visitante: str) -> Previsao`; `ValueError("Escolha dois times diferentes.")` se iguais; `ValueError` se time fora de `times_disponiveis()`
  - Reexportar `ArtefatosAusentes` em `app.controllers` para as views não importarem `app.models`.

- [ ] **Step 1: Escrever testes que falham** (requer artefatos da Task 4)

```python
def test_resultados_por_temporada_somam_100():
    r = resultados_por_temporada(partidas_com_features())
    assert np.allclose(r.groupby("temporada").pct.sum(), 100)

def test_faixas_elo_cobrem_todos_os_jogos():
    df = partidas_com_features()
    r = vitoria_por_diff_elo(df)
    assert r.jogos.sum() == (df.temporada >= 2006).sum() and len(r) == 8

def test_perfil_qualidade_formacao():
    p = perfil_qualidade().set_index("coluna")
    assert p.loc["formacao_mandante", "pct_vazio"] == pytest.approx(4975 / 8785 * 100, abs=0.1)
    assert p.loc["arena", "pct_vazio"] == 0

def test_prever_confronto_probabilidades():
    p = prever_confronto("Palmeiras", "Flamengo")
    assert p.p_mandante + p.p_empate + p.p_visitante == pytest.approx(1)

def test_prever_mesmo_time_erro():
    with pytest.raises(ValueError, match="dois times diferentes"):
        prever_confronto("Flamengo", "Flamengo")

def test_times_disponiveis_sao_os_20_de_2024():
    assert len(times_disponiveis()) == 20 and "Vitoria" in times_disponiveis()
```

- [ ] **Step 2: Rodar** `uv run pytest tests/test_controllers.py -v` → FAIL.
- [ ] **Step 3: Implementar** os 3 controllers. `prever_confronto` usa `estado.features_confronto(...)`, monta um DataFrame com `FEATURES` e chama `predict_proba`, mapeando pela ordem `CLASSES`.
- [ ] **Step 4: Rodar** `uv run pytest tests/test_controllers.py -v` → 6 PASS.

---

### Task 6: Views (páginas CRISP-DM) e app

**Files:**
- Create: `app/main.py`, `app/views/1_negocio.py`, `app/views/2_dados.py`, `app/views/3_preparacao.py`, `app/views/4_modelagem.py`, `app/views/5_avaliacao.py`, `app/views/6_simulador.py`
- Test: `tests/test_views.py`

**Interfaces:**
- Consumes: só `app.controllers` (Task 5)
- `app/main.py`: `st.navigation` com as 6 páginas, títulos "1. Entendimento do negócio" … "6. Simulador e recomendação"; `st.set_page_config(page_title="Confrontos do Brasileirão", layout="wide")`. Dados de controllers envoltos em `st.cache_data`.

Conteúdo de cada página (texto curto, em português, tirado do spec):
1. **Negócio:** contexto, quem se beneficia, pergunta do projeto (spec §1, texto literal da pergunta).
2. **Dados:** fonte, tabela dos 4 arquivos (spec §4), `perfil_qualidade()`, e os **3 gráficos de EDA** (plotly) cada um com título-descoberta e 1–2 frases de interpretação: (a) barras empilhadas de `resultados_por_temporada`, título "Jogar em casa vale quase metade das vitórias"; (b) `vitoria_por_diff_elo`; (c) `vitoria_por_forma`. Títulos de (b) e (c) escritos depois de ver os números, no formato descoberta.
3. **Preparação:** tabela problema → tratamento (spec §4, itens 1–9) e a regra de não vazamento.
4. **Modelagem:** tipo de tarefa (classificação 3 classes), como o Elo funciona (fórmula + constantes), variáveis `FEATURES` com explicação de uma linha cada, divisão treino 2006–2023 / teste 2024.
5. **Avaliação:** tabela `metricas`, matriz de confusão da logística (heatmap), coeficientes da logística (barras), acurácia quando confiante (`acuracia_confiante` em `fracao_confiante` dos jogos), limitação (empates raramente previstos; sem escalações).
6. **Simulador:** dois `selectbox` (mandante, visitante) de `times_disponiveis()`, barra horizontal com as 3 probabilidades, Elo e forma de cada time; recomendação: "quando o modelo dá ≥ 55% para um lado, acerta X% (vs. 47% da regra do mandante)", com X vindo de `obter_avaliacao()`.
- Páginas 5 e 6: em `ArtefatosAusentes`, `st.warning("Artefatos não encontrados. Rode: uv run python scripts/treinar.py")` e `st.stop()`. Página 6: em `ValueError`, `st.error(str(e))`.

- [ ] **Step 1: Escrever testes que falham** (`streamlit.testing.v1.AppTest`)

```python
@pytest.mark.parametrize("pagina", ["1_negocio", "2_dados", "3_preparacao", "4_modelagem", "5_avaliacao", "6_simulador"])
def test_pagina_renderiza_sem_excecao(pagina):
    at = AppTest.from_file(f"app/views/{pagina}.py", default_timeout=60).run()
    assert not at.exception

def test_simulador_mesmo_time_mostra_erro():
    at = AppTest.from_file("app/views/6_simulador.py", default_timeout=60).run()
    at.selectbox[0].select("Flamengo"); at.selectbox[1].select("Flamengo"); at.run()
    assert "dois times diferentes" in at.error[0].value

def test_views_nao_importam_models():
    for f in Path("app/views").glob("*.py"):
        assert "app.models" not in f.read_text()
```

- [ ] **Step 2: Rodar** `uv run pytest tests/test_views.py -v` → FAIL.
- [ ] **Step 3: Implementar** `app/main.py` e as 6 views.
- [ ] **Step 4: Rodar** `uv run pytest -v` → todos os testes PASS.
- [ ] **Step 5: Verificação manual:** `uv run streamlit run app/main.py --server.headless true`, abrir as 6 páginas, simular Palmeiras x Flamengo e Flamengo x Palmeiras (as probabilidades do mandante devem mudar com a inversão do mando). Registrar a tabela de métricas e os títulos finais dos gráficos (b) e (c) no resumo para o grupo.
