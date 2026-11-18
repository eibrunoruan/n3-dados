from pathlib import Path

import numpy as np
import pandas as pd

from app.config import DADOS_RAW

CSV_PARTIDAS = DADOS_RAW / "campeonato-brasileiro-full.csv"


def carregar_bruto(caminho: Path = CSV_PARTIDAS) -> pd.DataFrame:
    return pd.read_csv(caminho, dtype=str, keep_default_na=False)


def temporada_de(data: pd.Timestamp) -> int:
    # Jan/fev ainda pertencem à temporada iniciada no ano anterior.
    return data.year - 1 if data.month <= 2 else data.year


def carregar_partidas(caminho: Path = CSV_PARTIDAS) -> pd.DataFrame:
    bruto = carregar_bruto(caminho)
    # hora vazia vira meia-noite para não gerar NaT
    hora = bruto["hora"].str.strip().replace("", "00:00")
    data_hora = pd.to_datetime(
        bruto["data"].str.strip() + " " + hora, format="%d/%m/%Y %H:%M"
    )
    gols_mandante = bruto["mandante_Placar"].astype(int)
    gols_visitante = bruto["visitante_Placar"].astype(int)
    df = pd.DataFrame(
        {
            "id": bruto["ID"].astype(int),
            "temporada": data_hora.map(temporada_de).astype(int),
            "rodada": bruto["rodata"].astype(int),
            "data_hora": data_hora,
            "mandante": bruto["mandante"].str.strip(),
            "visitante": bruto["visitante"].str.strip(),
            "gols_mandante": gols_mandante,
            "gols_visitante": gols_visitante,
            "resultado": np.select(
                [gols_mandante > gols_visitante, gols_mandante < gols_visitante],
                ["M", "V"],
                default="E",
            ),
            "arena": bruto["arena"].str.strip(),
        }
    )
    return df.sort_values(["data_hora", "id"]).reset_index(drop=True)
