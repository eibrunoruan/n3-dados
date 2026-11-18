from dataclasses import dataclass, field

import pandas as pd

ELO_INICIAL = 1500.0
K = 20.0
VANTAGEM_MANDO = 60.0
REGRESSAO_TEMPORADA = 1 / 3
JANELA_FORMA = 5
JANELA_MANDO = 10
PPG_PADRAO = 1.37

FEATURES = ["diff_elo", "forma_mandante", "forma_visitante", "casa_mandante", "fora_visitante"]

_PONTOS_MANDANTE = {"M": 3, "E": 1, "V": 0}
_PONTOS_VISITANTE = {"M": 0, "E": 1, "V": 3}
_SCORE_MANDANTE = {"M": 1.0, "E": 0.5, "V": 0.0}


def _media(pontos: list[int], janela: int) -> float:
    recentes = pontos[-janela:]
    return sum(recentes) / len(recentes) if recentes else PPG_PADRAO


@dataclass
class EstadoTimes:
    elo: dict[str, float] = field(default_factory=dict)
    pontos: dict[str, list[int]] = field(default_factory=dict)
    pontos_casa: dict[str, list[int]] = field(default_factory=dict)
    pontos_fora: dict[str, list[int]] = field(default_factory=dict)
    temporada: int | None = None

    def features_confronto(self, mandante: str, visitante: str) -> dict[str, float]:
        elo_m = self.elo.get(mandante, ELO_INICIAL)
        elo_v = self.elo.get(visitante, ELO_INICIAL)
        return {
            "diff_elo": elo_m - elo_v,
            "forma_mandante": _media(self.pontos.get(mandante, []), JANELA_FORMA),
            "forma_visitante": _media(self.pontos.get(visitante, []), JANELA_FORMA),
            "casa_mandante": _media(self.pontos_casa.get(mandante, []), JANELA_MANDO),
            "fora_visitante": _media(self.pontos_fora.get(visitante, []), JANELA_MANDO),
            "elo_mandante": elo_m,
            "elo_visitante": elo_v,
        }

    def registrar(self, mandante: str, visitante: str, resultado: str) -> None:
        elo_m = self.elo.get(mandante, ELO_INICIAL)
        elo_v = self.elo.get(visitante, ELO_INICIAL)
        esperado = 1 / (1 + 10 ** ((elo_v - (elo_m + VANTAGEM_MANDO)) / 400))
        delta = K * (_SCORE_MANDANTE[resultado] - esperado)
        self.elo[mandante] = elo_m + delta
        self.elo[visitante] = elo_v - delta

        pts_m = _PONTOS_MANDANTE[resultado]
        pts_v = _PONTOS_VISITANTE[resultado]
        self.pontos.setdefault(mandante, []).append(pts_m)
        self.pontos.setdefault(visitante, []).append(pts_v)
        self.pontos_casa.setdefault(mandante, []).append(pts_m)
        self.pontos_fora.setdefault(visitante, []).append(pts_v)

    def avancar_temporada(self, nova: int) -> None:
        for time, valor in self.elo.items():
            self.elo[time] = ELO_INICIAL + (valor - ELO_INICIAL) * (1 - REGRESSAO_TEMPORADA)
        self.temporada = nova

    def to_dict(self) -> dict:
        return {
            "elo": dict(self.elo),
            "pontos": {t: list(p) for t, p in self.pontos.items()},
            "pontos_casa": {t: list(p) for t, p in self.pontos_casa.items()},
            "pontos_fora": {t: list(p) for t, p in self.pontos_fora.items()},
            "temporada": self.temporada,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EstadoTimes":
        return cls(
            elo=dict(d["elo"]),
            pontos={t: list(p) for t, p in d["pontos"].items()},
            pontos_casa={t: list(p) for t, p in d["pontos_casa"].items()},
            pontos_fora={t: list(p) for t, p in d["pontos_fora"].items()},
            temporada=d["temporada"],
        )


def calcular_features(partidas: pd.DataFrame) -> tuple[pd.DataFrame, EstadoTimes]:
    estado = EstadoTimes()
    linhas = []
    for jogo in partidas.itertuples(index=False):
        if estado.temporada is None:
            estado.temporada = int(jogo.temporada)
        elif jogo.temporada != estado.temporada:
            estado.avancar_temporada(int(jogo.temporada))
        linhas.append(estado.features_confronto(jogo.mandante, jogo.visitante))
        estado.registrar(jogo.mandante, jogo.visitante, jogo.resultado)
    features = pd.DataFrame(linhas, index=partidas.index)
    return pd.concat([partidas, features], axis=1), estado
