# n3-dados

Previsão de mandante / empate / visitante em partidas do Campeonato Brasileiro Série A (Streamlit, MVC, etapas CRISP-DM).

## Fonte dos dados

Dataset do Kaggle "Campeonato Brasileiro de Futebol" (Adão Duque): https://www.kaggle.com/datasets/adaoduque/campeonato-brasileiro-de-futebol

Os CSVs em `data/raw/` vêm do repositório GitHub do mesmo autor: https://github.com/adaoduque/Brasileirao_Dataset

## Instalar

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

```
uv run pytest
```
