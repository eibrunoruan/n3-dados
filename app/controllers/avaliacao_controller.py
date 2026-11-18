from app import config
from app.models.artefatos import carregar_avaliacao


def obter_avaliacao() -> dict:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    return carregar_avaliacao(config.ARTEFATOS)
