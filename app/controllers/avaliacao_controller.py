from app import config
from app.models import features, preditor
from app.models.artefatos import carregar_avaliacao


def obter_avaliacao() -> dict:
    """Propaga ArtefatosAusentes se os artefatos não foram gerados."""
    return carregar_avaliacao(config.ARTEFATOS)


def parametros_modelo() -> dict:
    """Constantes do Elo, das variáveis e da divisão treino/teste, para a página de modelagem."""
    nomes_features = ["ELO_INICIAL", "K", "VANTAGEM_MANDO", "REGRESSAO_TEMPORADA", "JANELA_FORMA",
                      "JANELA_MANDO", "PPG_PADRAO", "FEATURES"]
    nomes_preditor = ["PRIMEIRA_TEMPORADA_TREINO", "TEMPORADA_TESTE", "LIMIAR_CONFIANCA"]
    return {n: getattr(features, n) for n in nomes_features} | {n: getattr(preditor, n) for n in nomes_preditor}
