from app.models.artefatos import salvar
from app.models.features import calcular_features
from app.models.preditor import TEMPORADA_TESTE, avaliar, treinar_final
from app.models.repositorio import carregar_partidas


def main() -> None:
    partidas = carregar_partidas()
    df, estado = calcular_features(partidas)
    resultado = avaliar(df)
    modelo = treinar_final(df)
    estado.avancar_temporada(TEMPORADA_TESTE + 1)
    times = sorted(df[df.temporada == TEMPORADA_TESTE].mandante.unique())
    salvar(resultado, modelo, estado, times)

    print(f"Limiar de empate (escolhido em 2021–2023): {resultado.limiar_empate:.3f}")
    print(resultado.metricas.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Acertos por resultado real: {resultado.acertos_por_resultado}")
    print(f"Acurácia nos jogos confiantes: {resultado.acuracia_confiante:.4f}")
    print(f"Fração de jogos confiantes: {resultado.fracao_confiante:.4f}")
    print(f"Regra do mandante nos jogos confiantes: {resultado.acuracia_mandante_confiante:.4f}")
    print(f"Mandante vence fora do subconjunto confiante: {resultado.pct_mandante_vence_resto:.4f}")
    print(
        f"Jogos em que o modelo não previu M: {resultado.jogos_discordantes} "
        f"(modelo acertou {resultado.acertos_modelo_discordantes}, regra do mandante {resultado.acertos_mandante_discordantes})"
    )
    print(f"Empates previstos: {resultado.empates_previstos} de {resultado.total_jogos}")


if __name__ == "__main__":
    main()
