# n3-dados

Previsão de mandante / empate / visitante em partidas do Campeonato Brasileiro Série A (Streamlit, MVC, etapas CRISP-DM).

## Fonte dos dados

Dataset do Kaggle "Campeonato Brasileiro de Futebol" (Adão Duque): https://www.kaggle.com/datasets/adaoduque/campeonato-brasileiro-de-futebol

Os CSVs em `data/raw/` vêm do repositório GitHub do mesmo autor: https://github.com/adaoduque/Brasileirao_Dataset

## Instalar

O projeto usa **Python 3.12** (fixado em `.python-version` e `pyproject.toml`); o `uv` baixa essa versão sozinho.

```
uv sync
```

## Treinar

```
uv run python scripts/treinar.py
```

## Rodar

```
uv run streamlit run app/main.py
```

## Testar

Rode o treino antes dos testes: vários testes (avaliação, simulador e as páginas) dependem da pasta `artefatos/`, gerada por `scripts/treinar.py`.

```
uv run python scripts/treinar.py
uv run pytest
```

## Estrutura (MVC)

```
app/
  main.py                    só set_page_config + st.navigation
  config.py                  caminhos do projeto
  models/                    dados e regras (sem Streamlit nem Plotly)
    repositorio.py  features.py  preditor.py  artefatos.py
    conteudo.py              lê os textos de app/conteudo/
  conteudo/                  textos das páginas em Markdown
  controllers/               1 por página; entregam dados prontos para desenhar
    formato.py               formatação pt-BR dos números (48,7%)
    negocio_controller.py  dados_controller.py  preparacao_controller.py
    modelagem_controller.py  avaliacao_controller.py  simulador_controller.py
  views/                     1 por página; cada uma expõe render()
    negocio_view.py  dados_view.py  preparacao_view.py
    modelagem_view.py  avaliacao_view.py  simulador_view.py
    componentes/graficos.py  todas as figuras Plotly
scripts/treinar.py           treina e salva os artefatos
tests/
```

- **Model** (`app/models`): carrega e limpa os dados, calcula Elo e variáveis, treina e avalia os modelos, lê os textos; não conhece Streamlit nem Plotly.
- **Controller** (`app/controllers`): um por página; usa só models e config e devolve um `dataclass` com tabelas, números e textos já prontos.
- **View** (`app/views`): uma por página; `render()` chama o controller, monta os gráficos em `componentes/graficos.py` e desenha com `st.*`; não importa models.
