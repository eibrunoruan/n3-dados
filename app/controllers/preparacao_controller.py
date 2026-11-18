from dataclasses import dataclass

import pandas as pd

from app.models.conteudo import ler_conteudo

_PROBLEMAS = [
    (
        "A temporada não é o ano do calendário (a de 2020 terminou em fev/2021)",
        "Jan/fev pertencem à temporada iniciada no ano anterior (derivada da data), sem usar o ano do calendário",
    ),
    (
        "Formatos diferentes no início: 2003–2004 com 24 times, 2005 com 22",
        "Usar 2003–2005 só como aquecimento do Elo; treinar a partir de 2006 (20 times, 380 jogos)",
    ),
    (
        "2016 tem 379 jogos (Chapecoense x Atlético-MG não foi disputado)",
        "Manter o jogo faltante como está: é um fato, não um erro",
    ),
    ("Formação e técnico vazios em cerca de 57% e 52% dos jogos", "Descartar as colunas como variáveis"),
    (
        "Estatísticas zeradas nos jogos antigos e, de todo modo, só conhecidas depois do jogo",
        "Não usar: seria vazamento de dados",
    ),
    ('Empate codificado como "-" na coluna de vencedor', "Criar o alvo resultado (M, E ou V) a partir dos placares"),
    (
        "Jogadores só aparecem em gols e cartões, e só a partir de 2014",
        "Não usar jogadores no modelo; a falta de escalações vira limitação",
    ),
    (
        "45 nomes de times distintos: conferir se há grafias diferentes do mesmo clube",
        "Conferido: 45 nomes distintos, sem grafias duplicadas para o mesmo clube; nenhuma normalização necessária "
        "(só remoção de espaços nas pontas)",
    ),
    (
        "Clube renomeado: Grêmio Barueri (2009, \"Barueri\") e Grêmio Prudente (2010) são o mesmo clube",
        "Não unificar: renomeações de clube são tratadas como times distintos (o Elo recomeça)",
    ),
    ("Sem IDs ou jogos duplicados", "Nenhum tratamento necessário"),
]


@dataclass
class DadosPreparacao:
    problemas: pd.DataFrame
    regra_vazamento: str


def dados_da_pagina() -> DadosPreparacao:
    return DadosPreparacao(
        problemas=pd.DataFrame(_PROBLEMAS, columns=["Problema", "Tratamento"]),
        regra_vazamento=ler_conteudo("preparacao_vazamento"),
    )
